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

public:
    Network(int n_in, int n_out)
    {
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        for (int i = 0; i < n_in; ++i)
        {
            all_nodes.emplace_back(0.0);
            inputs.push_back(&all_nodes.back());
        }
        for (int i = 0; i < n_out; ++i)
        {
            all_nodes.emplace_back(1.0);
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

    void evolve(double current_error, double threshold_error)
    {
        current_epoch++;
        for (auto &n : all_nodes)
            n.grow_older();

        // 1. Phase de croissance (Mutation)
        if (current_epoch > 2000 && current_epoch % 3000 == 0 && current_error > threshold_error)
        {
            std::uniform_real_distribution<double> chance(0.0, 1.0);
            if (chance(gen) < 0.4)
                mutate_add_node();
            else
                mutate_add_link();
        }

        // 2. Phase de réduction (Pruning + Apoptose)
        if (current_epoch > 10000 && current_epoch % 4000 == 0)
        {
            prune_connections(0.02);
            cleanup_nodes(); // Nettoyage des nœuds devenus orphelins
        }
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

        // 1. COPIER les données du lien (pas de référence direct au vecteur ici !)
        int link_idx = std::uniform_int_distribution<int>(0, target_node->get_back_links().size() - 1)(gen);
        Link old_link_data = target_node->get_back_links()[link_idx];
        Node *prev_n = old_link_data.prev_node;
        double old_weight = old_link_data.weight;

        // 2. Supprimer proprement l'ancien lien AVANT d'ajouter les nouveaux
        // On retire le lien des forward_links du parent
        prev_n->unregister_forward_link(&(target_node->get_back_links()[link_idx]));
        // On retire le lien des back_links de la cible
        target_node->get_back_links().erase(target_node->get_back_links().begin() + link_idx);

        // 3. Création du nouveau noeud
        double new_depth = (prev_n->get_depth() + target_node->get_depth()) / 2.0;
        all_nodes.emplace_back(new_depth);
        Node *new_node = &all_nodes.back();

        // 4. Initialisation du biais aléatoire
        std::uniform_real_distribution<double> dist(-1.0, 1.0);

        std::uniform_real_distribution<double> bias_dist(-1.0, 1.0); // Biais aléatoire
        new_node->set_bias(bias_dist(gen));

        // 5. Connexion : Prev -> New_Node
        std::uniform_real_distribution<double> weight_dist(0.5, 1.5);
        new_node->add_back_link(prev_n, weight_dist(gen));
        prev_n->register_forward_link(&new_node->get_back_links().back());

        // 6. Connexions additionnelles (Combinaisons linéaires)
        for (auto &potential_source : all_nodes)
        {
            if (potential_source.get_depth() < new_node->get_depth() && &potential_source != prev_n)
            {
                if (std::uniform_real_distribution<double>(0, 1)(gen) < 0.3)
                {
                    new_node->add_back_link(&potential_source, dist(gen));
                    potential_source.register_forward_link(&new_node->get_back_links().back());
                }
            }
        }

        // 7. Connexion : New_Node -> Target
        target_node->add_back_link(new_node, old_weight);
        new_node->register_forward_link(&target_node->get_back_links().back());

        std::cout << "[Mutation] Noeud insere entre " << prev_n->get_depth() << " et " << target_node->get_depth() << std::endl;
    }

    void mutate_add_link()
    {
        std::vector<Node *> all_ptr;
        for (auto &n : all_nodes)
            all_ptr.push_back(&n);

        std::uniform_int_distribution<int> dist(0, all_ptr.size() - 1);
        Node *n1 = all_ptr[dist(gen)];
        Node *n2 = all_ptr[dist(gen)];

        if (n1->get_depth() < n2->get_depth())
        {
            for (auto &link : n2->get_back_links())
                if (link.prev_node == n1)
                    return;

            std::uniform_real_distribution<double> weight_dist(-1.0, 1.0);
            n2->add_back_link(n1, weight_dist(gen));
            n1->register_forward_link(&n2->get_back_links().back());
            std::cout << "[Mutation] Skip-Link cree (" << n1->get_depth() << " -> " << n2->get_depth() << ")" << std::endl;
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
            outputs[i]->set_gradient(err * Node::d_sigmoid(outputs[i]->get_output()));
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
            n->set_gradient(err_sum * Node::d_sigmoid(n->get_output()));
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

            // On ne touche jamais aux entrées ni aux sorties
            bool is_io = false;
            bool is_out = false;
            for (auto *i : inputs)
                if (i == n)
                    is_io = true;
            for (auto *o : outputs)
                if (o == n)
                    is_out = true;

            if (!is_io && !is_out)
            {
                // Si le noeud est "mort" (plus d'entrée ou plus de sortie)
                if (n->get_back_links().empty() || n->get_forward_links().empty())
                {

                    // CRUCIAL : Avant de supprimer le noeud, il faut que ses
                    // liens restants soient proprement déconnectés chez les voisins
                    for (auto &link : n->get_back_links())
                    {
                        link.prev_node->unregister_forward_link(&link);
                    }
                    for (auto *f_link : n->get_forward_links())
                    {
                        // Ici c'est plus complexe, car le voisin doit supprimer
                        // ce lien de ses back_links.
                        auto &bl = f_link->next_node->get_back_links();
                        bl.erase(std::remove_if(bl.begin(), bl.end(), [n](const Link &l)
                                                { return l.prev_node == n; }),
                                 bl.end());
                    }

                    it = all_nodes.erase(it);
                    std::cout << "[Apoptose] Noeud inutile supprime." << std::endl;
                    continue;
                }
            }
            ++it;
        }
    }

    void save(const std::string &filename)
    {
        std::ofstream file(filename);
        if (!file.is_open())
            return;

        // On crée une map pour associer chaque adresse de Node à un ID (0, 1, 2...)
        std::map<Node *, int> node_to_id;
        int id = 0;
        for (auto &n : all_nodes)
            node_to_id[&n] = id++;

        // 1. Sauvegarder le nombre de noeuds
        file << all_nodes.size() << "\n";

        // 2. Sauvegarder chaque noeud (ID, Depth, Bias, IsInput, IsOutput)
        for (auto &n : all_nodes)
        {
            bool is_in = false, is_out = false;
            for (auto *i : inputs)
                if (i == &n)
                    is_in = true;
            for (auto *o : outputs)
                if (o == &n)
                    is_out = true;

            file << node_to_id[&n] << " " << n.get_depth() << " " << n.get_bias()
                 << " " << is_in << " " << is_out << "\n";
        }

        // 3. Sauvegarder les liens
        int total_links = 0;
        for (auto &n : all_nodes)
            total_links += n.get_back_links().size();
        file << total_links << "\n";

        for (auto &n : all_nodes)
        {
            for (auto &link : n.get_back_links())
            {
                file << node_to_id[link.prev_node] << " " << node_to_id[&n] << " " << link.weight << "\n";
            }
        }

        file.close();
        std::cout << "Le cerveau a été cryogénisé dans " << filename << std::endl;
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

        // Reconstruction des noeuds
        for (size_t i = 0; i < num_nodes; ++i)
        {
            int id;
            double d, b;
            bool is_in, is_out;
            file >> id >> d >> b >> is_in >> is_out;

            all_nodes.emplace_back(d);
            Node *new_n = &all_nodes.back();
            new_n->set_bias(b);
            id_to_node[id] = new_n;

            if (is_in)
                inputs.push_back(new_n);
            if (is_out)
                outputs.push_back(new_n);
        }

        // Reconstruction des liens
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
        file.close();
        std::cout << "Le cerveau a été réveillé avec succès !" << std::endl;
    }

    void export_graphviz(const std::string &filename)
    {
        std::ofstream file(filename);
        if (!file.is_open())
            return;

        // Début du fichier DOT (graphe orienté, de gauche à droite)
        file << "digraph G {\n";
        file << "  rankdir=LR;\n"; // Left to Right
        file << "  node [style=filled, shape=circle];\n\n";

        // Map pour les IDs (comme pour save())
        std::map<Node *, int> node_to_id;
        int id = 0;
        for (auto &n : all_nodes)
            node_to_id[&n] = id++;

        // 1. Définir les Noeuds avec des styles différents
        for (auto &n : all_nodes)
        {
            Node *n_ptr = &n;
            file << "  " << node_to_id[n_ptr] << " [label=\"ID:" << node_to_id[n_ptr]
                 << "\\nd=" << std::fixed << std::setprecision(2) << n.get_depth()
                 << "\\nb=" << std::setprecision(1) << n.get_bias() << "\"";

            // Couleur selon le type de noeud
            bool is_in = false;
            for (auto *i : inputs)
                if (i == n_ptr)
                    is_in = true;
            bool is_out = false;
            for (auto *o : outputs)
                if (o == n_ptr)
                    is_out = true;

            if (is_in)
                file << ", fillcolor=\"#ccffcc\", shape=box"; // Vert pour Entrées
            else if (is_out)
                file << ", fillcolor=\"#ffcccc\", shape=doublecircle"; // Rouge pour Sorties
            else
                file << ", fillcolor=\"#eeeeee\""; // Gris pour Cachés

            file << "];\n";
        }
        file << "\n";

        // 2. Définir les Liens (épaisseur selon le poids, couleur selon le signe)
        for (auto &n : all_nodes)
        {
            for (auto &link : n.get_back_links())
            {
                int src_id = node_to_id[link.prev_node];
                int dst_id = node_to_id[&n];
                double w = link.weight;

                // Épaisseur (penwidth) proportionnelle à la valeur absolue du poids (min 0.5)
                double thickness = std::max(0.5, std::abs(w) / 2.0);

                // Couleur : Bleu pour positif (excitation), Rouge pour négatif (inhibition)
                std::string color = (w > 0) ? "#0000cc" : "#cc0000";

                file << "  " << src_id << " -> " << dst_id
                     << " [label=\"" << std::fixed << std::setprecision(2) << w << "\""
                     << ", penwidth=" << thickness
                     << ", color=\"" << color << "\""
                     << ", fontcolor=\"" << color << "\"];\n";
            }
        }

        file << "}\n";
        file.close();
        std::cout << "Fichier Graphviz généré : " << filename << std::endl;
    }
};