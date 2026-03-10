#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
#include <random>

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
    std::vector<Link *> forward_links;
    std::vector<Link> back_links;

public:
    Node(double d = 0.0) : depth(d) {}

    static double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
    static double d_sigmoid(double out) { return out * (1.0 - out); }

    void set_output(double val) { output = val; }
    double get_output() const { return output; }
    void set_gradient(double g) { gradient = g; }
    double get_gradient() const { return gradient; }
    double get_depth() const { return depth; }
    void grow_older() { age++; }
    int get_age() const { return age; }

    double get_bias() const { return bias; }
    void set_bias(double b) { bias = b; }

    double process_output()
    {
        if (back_links.empty())
            return output;
        double sum = bias;
        for (const auto &link : back_links)
        {
            sum += link.weight * link.prev_node->get_output();
        }
        output = sigmoid(sum);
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
        forward_links.erase(
            std::remove(forward_links.begin(), forward_links.end(), link_to_remove),
            forward_links.end());
    }

    void update_weights(double lr)
    {
        for (auto &link : back_links)
        {
            link.weight += lr * gradient * link.prev_node->get_output();
        }
        bias += lr * gradient;
    }

    int prune(double threshold, std::default_random_engine &gen)
    {
        if (age < 2000)
            return 0;
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        int removed_count = 0;

        auto it = std::remove_if(back_links.begin(), back_links.end(), [&](const Link &link)
                                 {
            double abs_w = std::abs(link.weight);
            if (abs_w < threshold) {
                if (dist(gen) > (abs_w / threshold)) {
                    link.prev_node->unregister_forward_link(const_cast<Link*>(&link));
                    removed_count++;
                    return true;
                }
            }
            return false; });
        back_links.erase(it, back_links.end());
        return removed_count;
    }

    std::vector<Link> &get_back_links() { return back_links; }
    const std::vector<Link *> &get_forward_links() const { return forward_links; }
};