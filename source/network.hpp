#pragma once
#include <vector>
#include <list>
#include <random>
#include <iostream>
#include <algorithm>
#include <fstream>
#include <map>
#include <sstream>
#include <iomanip>

#include "node.hpp"

class Network
{
    std::list<Node> all_nodes;
    std::vector<Node *> inputs;
    std::vector<Node *> outputs;
    std::default_random_engine gen;
    int current_epoch = 0;

    double current_lr = 0.02;
    double last_error = 1.0;
    int stagnation_counter = 0;

public:
    Network(int n_in, int n_out)
    {
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        for (int i = 0; i < n_in; ++i)
        {
            all_nodes.emplace_back(0.0, Activation::SIGMOID);
            inputs.push_back(&all_nodes.back());
        }
        for (int i = 0; i < n_out; ++i)
        {
            all_nodes.emplace_back(1.0, Activation::SIGMOID);
            outputs.push_back(&all_nodes.back());
        }
        for (auto *out_n : outputs)
        {
            for (auto *in_n : inputs)
            {
                out_n->add_back_link(in_n, dist(gen));
                in_n->register_forward_link(&out_n->get_back_links().back());
            }
        }
    }

    size_t get_node_count() const { return all_nodes.size(); }
    double get_lr() const { return current_lr; }

    void mutate_add_node_targeted()
    {
        // 1. Identification du noeud cible (celui qui a le plus gros gradient/erreur)
        Node *target_node = find_most_erroneous_path();
        if (!target_node || target_node->get_back_links().empty())
        {
            mutate_add_node();
            return;
        }

        // 2. Sélection du lien à "assister"
        int link_idx = std::uniform_int_distribution<int>(0, target_node->get_back_links().size() - 1)(gen);
        auto it_link = target_node->get_back_links().begin();
        std::advance(it_link, link_idx);
        Node *prev_node = it_link->prev_node;
        double old_weight = it_link->weight;

        // 3. Calcul de la profondeur (Tassement pour rester dans la zone active)
        double new_depth = (prev_node->get_depth() + target_node->get_depth()) / 2.0;
        if (new_depth > 0.85)
        {
            new_depth = 0.60 + std::uniform_real_distribution<double>(0, 0.20)(gen);
        }

        // 4. Création du nouveau noeud ReLU
        all_nodes.emplace_back(new_depth, Activation::RELU);
        Node *new_node = &all_nodes.back();
        new_node->set_bias(0.0);

        // 5. ANCRAGE GÉOMÉTRIQUE (GPS Non-linéaire)
        // On connecte systématiquement à une des entrées complexes (sin, x², etc.)
        // Poids non-dépendant du LR pour garantir un impact structurel.
        if (inputs.size() > 2)
        {
            int idx_geo = std::uniform_int_distribution<int>(2, inputs.size() - 1)(gen);
            double w_geo = std::uniform_real_distribution<double>(-0.5, 0.5)(gen);
            new_node->add_back_link(inputs[idx_geo], w_geo);
            inputs[idx_geo]->register_forward_link(&new_node->get_back_links().back());
        }

        // 6. CONNEXIONS VOISINES : Initialisation à ZERO
        std::vector<Node *> potential;
        for (auto &n : all_nodes)
        {
            if (&n != new_node && n.get_depth() < new_node->get_depth() && &n != prev_node)
                potential.push_back(&n);
        }

        if (!potential.empty())
        {
            std::shuffle(potential.begin(), potential.end(), gen);
            for (int i = 0; i < std::min((int)potential.size(), 2); ++i)
            {
                new_node->add_back_link(potential[i], 0.0);
                potential[i]->register_forward_link(&new_node->get_back_links().back());
            }
        }

        // 7. ARCHITECTURE RÉSIDUELLE (Bypass 50/50)
        it_link->weight *= 0.5;
        new_node->add_back_link(prev_node, 1.0);
        prev_node->register_forward_link(&new_node->get_back_links().back());

        target_node->add_back_link(new_node, old_weight * 0.5);
        new_node->register_forward_link(&target_node->get_back_links().back());

        std::cout << "[Thermal Fusion] D:" << std::fixed << std::setprecision(3) << new_depth
                  << " | GPS & Bypass activés" << std::endl;
    }
    void evolve(double current_error, double threshold_error)
    {
        current_epoch++;
        for (auto &n : all_nodes)
            n.grow_older();

        double improvement = last_error - current_error;
        last_error = current_error;

        // Mise à jour du compteur de stagnation
        if (improvement < 0.00001)
            stagnation_counter++;
        else
            stagnation_counter = 0;

        double max_lr = 0.02;

        // --- 1. STRATÉGIE DE TEMPÉRATURE (Learning Rate) ---
        if (stagnation_counter > 400 && current_error > 0.02)
        {
            // RÉVEIL AGRESSIF : On relance la plasticité du réseau
            current_lr = std::min(max_lr, current_lr * 3.0);
            std::cout << "[BOOST] Relance thermique (Err: " << current_error << ")" << std::endl;

            // Injection structurelle immédiate pour briser le minimum local
            for (int i = 0; i < 5; ++i)
                mutate_add_link();
            for (int k = 0; k < 5; ++k)
                mutate_kick_bias();

            stagnation_counter = 0;
        }
        else if (improvement < 0.0001 && current_error > 0.08)
        {
            // RÉCHAUFFEMENT LÉGER : On maintient une certaine agitation
            current_lr = std::min(max_lr, current_lr * 1.04);
        }
        else
        {
            // REFROIDISSEMENT LENT : On stabilise les poids
            // On garde un plancher à 0.001 pour permettre aux liens de bouger un minimum
            current_lr = std::max(0.001, current_lr * 0.995);
        }

        // --- 2. MUTATION STRUCTURELLE ---
        // On ne mute que périodiquement et si l'erreur est au-dessus du seuil
        if (current_epoch % 200 == 0 && current_error > threshold_error)
        {
            double mutation_chance = (current_lr / max_lr);
            double r = std::uniform_real_distribution<double>(0, 1)(gen);

            // On équilibre l'ajout de noeuds (complexité) et de liens (coordination)
            if (r < mutation_chance * 0.4)
            {
                mutate_add_node_targeted();
            }
            else if (r < mutation_chance)
            {
                mutate_add_link();
            }
        }

        // --- 3. PRUNING THERMIQUE (Nettoyage) ---
        if (current_epoch % 1000 == 0)
        {
            // Le seuil de pruning est plus agressif quand le réseau est "froid"
            double p_thresh = (current_lr < 0.005) ? 0.15 : 0.05;
            int total_removed = 0;

            for (auto &n : all_nodes)
            {
                // DÉLAI DE GRÂCE : On ne supprime pas les neurones/liens trop jeunes
                // Ils doivent avoir au moins 5000 époques pour prouver leur utilité
                if (n.get_depth() > 0.0 && n.get_age() > 5000)
                {
                    total_removed += n.prune(p_thresh, gen);
                }
            }

            if (total_removed > 0)
            {
                std::cout << "[Pruning] " << total_removed << " liens supprimés (Seuil: " << p_thresh << ")" << std::endl;
            }

            // Nettoyage des noeuds orphelins sans entrées ou sorties
            cleanup_nodes();
        }
    }

    void mutate_kick_bias()
    {
        if (all_nodes.empty())
            return;
        auto it = all_nodes.begin();
        std::advance(it, std::uniform_int_distribution<int>(0, all_nodes.size() - 1)(gen));
        it->set_bias(it->get_bias() + std::uniform_real_distribution<double>(-0.5, 0.5)(gen));
    }

    void mutate_add_node()
    {
        std::vector<Node *> candidates;
        for (auto &n : all_nodes)
            if (!n.get_back_links().empty())
                candidates.push_back(&n);
        if (candidates.empty())
            return;

        Node *target_node = candidates[std::uniform_int_distribution<int>(0, candidates.size() - 1)(gen)];
        int link_idx = std::uniform_int_distribution<int>(0, target_node->get_back_links().size() - 1)(gen);
        auto it_link = target_node->get_back_links().begin();
        std::advance(it_link, link_idx);

        Node *prev_n = it_link->prev_node;
        double old_weight = it_link->weight;
        prev_n->unregister_forward_link(&(*it_link));
        target_node->get_back_links().erase(it_link);

        double new_depth = (prev_n->get_depth() + target_node->get_depth()) / 2.0;
        all_nodes.emplace_back(new_depth, Activation::RELU);
        Node *new_node = &all_nodes.back();
        new_node->set_bias(0.01);

        new_node->add_back_link(prev_n, 1.0);
        prev_n->register_forward_link(&new_node->get_back_links().back());
        target_node->add_back_link(new_node, old_weight);
        new_node->register_forward_link(&target_node->get_back_links().back());
    }

    void mutate_add_link()
    {
        if (all_nodes.size() < 2)
            return;
        std::vector<Node *> all_ptr;
        for (auto &n : all_nodes)
            all_ptr.push_back(&n);

        for (int trial = 0; trial < 15; ++trial)
        {
            Node *n1, *n2;
            // 30% de chance de créer une Skip-Connection depuis une entrée complexe
            if (std::uniform_real_distribution<double>(0, 1)(gen) < 0.3 && inputs.size() > 2)
            {
                n1 = inputs[std::uniform_int_distribution<int>(2, inputs.size() - 1)(gen)];
                // On cible un noeud dans la deuxième moitié du réseau
                std::vector<Node *> deep_nodes;
                for (auto *node : all_ptr)
                    if (node->get_depth() > 0.5)
                        deep_nodes.push_back(node);
                if (deep_nodes.empty())
                    continue;
                n2 = deep_nodes[std::uniform_int_distribution<int>(0, deep_nodes.size() - 1)(gen)];
            }
            else
            {
                n1 = all_ptr[std::uniform_int_distribution<int>(0, all_ptr.size() - 1)(gen)];
                n2 = all_ptr[std::uniform_int_distribution<int>(0, all_ptr.size() - 1)(gen)];
            }

            if (n1->get_depth() < n2->get_depth())
            {
                bool exists = false;
                for (auto &link : n2->get_back_links())
                    if (link.prev_node == n1)
                    {
                        exists = true;
                        break;
                    }

                if (!exists)
                {
                    // Init thermique mais avec un minimum de force pour exister
                    double scale = std::max(0.1, current_lr * 10.0);
                    n2->add_back_link(n1, std::uniform_real_distribution<double>(-scale, scale)(gen));
                    n1->register_forward_link(&n2->get_back_links().back());
                    return;
                }
            }
        }
    }

    std::vector<double> predict(const std::vector<double> &input_values)
    {
        for (size_t i = 0; i < input_values.size(); ++i)
            inputs[i]->set_output(input_values[i]);
        std::vector<Node *> sorted;
        for (auto &n : all_nodes)
            sorted.push_back(&n);
        std::sort(sorted.begin(), sorted.end(), [](Node *a, Node *b)
                  { return a->get_depth() < b->get_depth(); });
        for (auto *n : sorted)
            if (n->get_depth() > 0.0)
                n->process_output();
        std::vector<double> res;
        for (auto *n : outputs)
            res.push_back(n->get_output());
        return res;
    }

    void train(const std::vector<double> &targets, double lr)
    {
        for (size_t i = 0; i < outputs.size(); ++i)
        {
            double err = targets[i] - outputs[i]->get_output();
            outputs[i]->set_gradient(err * outputs[i]->get_activation_derivative());
        }
        std::vector<Node *> sorted;
        for (auto &n : all_nodes)
            sorted.push_back(&n);
        std::sort(sorted.begin(), sorted.end(), [](Node *a, Node *b)
                  { return a->get_depth() > b->get_depth(); });

        for (auto *n : sorted)
        {
            if (n->get_depth() == 0.0 || std::find(outputs.begin(), outputs.end(), n) != outputs.end())
                continue;
            double err_sum = 0.0;
            for (const auto *link : n->get_forward_links())
                err_sum += link->weight * link->next_node->get_gradient();
            n->set_gradient(err_sum * n->get_activation_derivative());
        }
        for (auto &n : all_nodes)
            if (n.get_depth() > 0.0)
                n.update_weights(lr);
    }

    void prune_connections(double threshold)
    {
        int total = 0;
        for (auto &n : all_nodes)
            if (n.get_depth() > 0.0)
                total += n.prune(threshold, gen);
        if (total > 0)
            std::cout << "[Pruning] " << total << " liens supprimes." << std::endl;
    }

    void cleanup_nodes()
    {
        auto it = all_nodes.begin();
        while (it != all_nodes.end())
        {
            Node *n = &(*it);
            bool is_io = false;
            for (auto *i : inputs)
                if (i == n)
                    is_io = true;
            for (auto *o : outputs)
                if (o == n)
                    is_io = true;

            if (!is_io && (n->get_back_links().empty() || n->get_forward_links().empty()))
            {
                for (auto &link : n->get_back_links())
                    link.prev_node->unregister_forward_link(&link);
                for (auto *f_link : n->get_forward_links())
                {
                    auto &bl = f_link->next_node->get_back_links();
                    bl.erase(std::remove_if(bl.begin(), bl.end(), [n](const Link &l)
                                            { return l.prev_node == n; }),
                             bl.end());
                }
                it = all_nodes.erase(it);
                continue;
            }
            ++it;
        }
    }

    Node *find_most_erroneous_path()
    {
        if (outputs.empty())
            return nullptr;
        Node *worst_out = outputs[0];
        double max_grad = std::abs(outputs[0]->get_gradient());
        for (auto *out : outputs)
        {
            if (std::abs(out->get_gradient()) > max_grad)
            {
                max_grad = std::abs(out->get_gradient());
                worst_out = out;
            }
        }
        if (worst_out->get_back_links().empty())
            return worst_out;
        int idx = std::uniform_int_distribution<int>(0, worst_out->get_back_links().size() - 1)(gen);
        auto it = worst_out->get_back_links().begin();
        std::advance(it, idx);
        return worst_out;
    }

    void save(const std::string &filename)
    {
        std::ofstream file(filename);
        if (!file.is_open())
            return;
        std::map<Node *, int> node_to_id;
        int id = 0;
        for (auto &n : all_nodes)
            node_to_id[&n] = id++;
        file << all_nodes.size() << "\n";
        for (auto &n : all_nodes)
        {
            bool is_in = false, is_out = false;
            for (auto *i : inputs)
                if (i == &n)
                    is_in = true;
            for (auto *o : outputs)
                if (o == &n)
                    is_out = true;
            file << node_to_id[&n] << " " << n.get_depth() << " " << n.get_bias() << " " << (int)n.get_activation_type() << " " << is_in << " " << is_out << "\n";
        }
        int total_links = 0;
        for (auto &n : all_nodes)
            total_links += n.get_back_links().size();
        file << total_links << "\n";
        for (auto &n : all_nodes)
            for (auto &link : n.get_back_links())
                file << node_to_id[link.prev_node] << " " << node_to_id[&n] << " " << link.weight << "\n";
        file.close();
    }

    void load(const std::string &filename)
    {
        std::ifstream file(filename);
        if (!file.is_open())
            return;
        all_nodes.clear();
        inputs.clear();
        outputs.clear();
        size_t num_nodes;
        file >> num_nodes;
        std::vector<Node *> id_to_node(num_nodes);
        for (size_t i = 0; i < num_nodes; ++i)
        {
            int id, act_int;
            double d, b;
            bool is_in, is_out;
            file >> id >> d >> b >> act_int >> is_in >> is_out;
            all_nodes.emplace_back(d, (Activation)act_int);
            Node *new_n = &all_nodes.back();
            new_n->set_bias(b);
            id_to_node[id] = new_n;
            if (is_in)
                inputs.push_back(new_n);
            if (is_out)
                outputs.push_back(new_n);
        }
        int num_links;
        file >> num_links;
        for (int i = 0; i < num_links; ++i)
        {
            int src_id, dst_id;
            double w;
            file >> src_id >> dst_id >> w;
            Node *src = id_to_node[src_id];
            Node *dst = id_to_node[dst_id];
            dst->add_back_link(src, w);
            src->register_forward_link(&(dst->get_back_links().back()));
        }
    }

    void export_graphviz(const std::string &filename)
    {
        std::ofstream file(filename);
        if (!file.is_open())
            return;
        file << "digraph G {\n  rankdir=LR; splines=true; node [style=filled, fontname=\"Arial\"];\n";
        std::map<Node *, int> node_to_id;
        int id = 0;
        for (auto &n : all_nodes)
            node_to_id[&n] = id++;
        for (auto &n : all_nodes)
        {
            int nid = node_to_id[&n];
            std::string act = (n.get_activation_type() == Activation::RELU) ? "ReLU" : "Sig";
            file << "  " << nid << " [label=\"ID:" << nid << "\\n"
                 << act << "\\nd=" << std::fixed << std::setprecision(2) << n.get_depth() << "\"";
            bool is_in = false, is_out = false;
            for (auto *i : inputs)
                if (i == &n)
                    is_in = true;
            for (auto *o : outputs)
                if (o == &n)
                    is_out = true;
            if (is_in)
                file << ", fillcolor=\"#ccffcc\", shape=box";
            else if (is_out)
                file << ", fillcolor=\"#ffcccc\", shape=doublecircle";
            else
                file << ", fillcolor=\"#eeeeee\", shape=circle";
            file << "];\n";
        }
        for (auto &n : all_nodes)
        {
            for (auto &link : n.get_back_links())
            {
                double w = link.weight;
                if (std::abs(w) < 0.01)
                    continue;
                file << "  " << node_to_id[link.prev_node] << " -> " << node_to_id[&n] << " [label=\"" << std::fixed << std::setprecision(2) << w << "\", penwidth=" << std::max(0.5, std::abs(w) / 2.0) << ", color=\"" << (w > 0 ? "#0000cc" : "#cc0000") << "\"];\n";
            }
        }
        file << "}\n";
    }
};