#pragma once
#include <vector>
#include <list> // Ajouté pour la stabilité des pointeurs
#include <cmath>
#include <algorithm>
#include <random>

enum class Activation
{
    SIGMOID,
    RELU
};

class Node;

struct Link
{
    double weight;
    Node *prev_node;
    Node *next_node;
};

class Node
{
    double bias = 0.0;
    double output = 0.0;
    double gradient = 0.0;
    double depth = 0.0;
    int age = 0;
    Activation act_type = Activation::SIGMOID;

    std::vector<Link *> forward_links;
    // CHANGEMENT CRUCIAL : std::list garantit que l'adresse de Link ne change JAMAIS
    std::list<Link> back_links;

public:
    Node(double d = 0.0, Activation act = Activation::SIGMOID)
        : depth(d), act_type(act) {}

    static double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
    static double d_sigmoid(double out) { return out * (1.0 - out); }
    static double relu(double x) { return x > 0 ? x : 0; }
    static double d_relu(double out) { return out > 0 ? 1.0 : 0.0; }

    void set_output(double val) { output = val; }
    double get_output() const { return output; }
    void set_gradient(double g) { gradient = g; }
    double get_gradient() const { return gradient; }
    double get_depth() const { return depth; }
    void grow_older() { age++; }
    int get_age() const { return age; }
    double get_bias() const { return bias; }
    void set_bias(double b) { bias = b; }
    Activation get_activation_type() const { return act_type; }
    void set_activation_type(Activation a) { act_type = a; }

    double get_activation_derivative() const
    {
        return (act_type == Activation::RELU) ? d_relu(output) : d_sigmoid(output);
    }

    double process_output()
    {
        if (back_links.empty())
            return output;
        double sum = bias;
        for (const auto &link : back_links)
        {
            sum += link.weight * link.prev_node->get_output();
        }
        output = (act_type == Activation::RELU) ? relu(sum) : sigmoid(sum);
        return output;
    }

    void add_back_link(Node *source, double w)
    {
        back_links.push_back({w, source, this});
    }

    void register_forward_link(Link *link)
    {
        forward_links.push_back(link);
    }

    void unregister_forward_link(Link *link_to_remove)
    {
        auto it = std::find(forward_links.begin(), forward_links.end(), link_to_remove);
        if (it != forward_links.end())
        {
            forward_links.erase(it);
        }
    }

    void update_weights(double lr)
    {
        // On réduit l'impact des poids pour éviter que les neurones ne "figent"
        double clipped_grad = std::max(-1.0, std::min(1.0, gradient));

        for (auto &link : back_links)
        {
            link.weight += lr * clipped_grad * link.prev_node->get_output();
            // On baisse la limite max des poids de 20.0 à 8.0 pour garder de la sensibilité
            link.weight = std::max(-8.0, std::min(8.0, link.weight));
        }
        bias += lr * clipped_grad * 0.5;
    }

    int prune(double threshold, std::default_random_engine &gen)
    {
        if (age < 5000)
            return 0;
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        int removed_count = 0;

        auto it = back_links.begin();
        while (it != back_links.end())
        {
            double abs_w = std::abs(it->weight);
            if (abs_w < threshold && dist(gen) > (abs_w / threshold))
            {
                it->prev_node->unregister_forward_link(&(*it));
                it = back_links.erase(it);
                removed_count++;
            }
            else
            {
                ++it;
            }
        }
        return removed_count;
    }

    std::list<Link> &get_back_links() { return back_links; }
    const std::vector<Link *> &get_forward_links() const { return forward_links; }
};