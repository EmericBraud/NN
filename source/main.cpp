#include <iostream>
#include <vector>
#include "network.hpp"

int main()
{
    Network nn(2, 1);
    std::vector<std::vector<double>> inputs = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    std::vector<std::vector<double>> targets = {{0}, {1}, {1}, {0}};

    for (int i = 0; i < 150000; ++i)
    {
        double err = 0.0;
        for (size_t j = 0; j < 4; ++j)
        {
            nn.predict(inputs[j]);
            nn.train(targets[j], 0.3);
            err += std::abs(targets[j][0] - nn.predict(inputs[j])[0]);
        }

        // La magie opère ici : le réseau décide s'il doit muter ou pruner
        nn.evolve(err, 0.05);

        if (i % 10000 == 0)
            std::cout << "Epoch " << i << " | Error: " << err << " | Nodes: " << nn.get_node_count() << std::endl;
        if (err < 0.05 && i > 10000)
            break;
    }

    for (auto &in : inputs)
        std::cout << in[0] << "," << in[1] << " -> " << nn.predict(in)[0] << std::endl;

    nn.save("cerveau_xor.nn");

    // --- Plus tard ou dans un autre programme ---
    Network nn2(0, 0); // On crée un réseau vide
    nn2.load("cerveau_xor.nn");

    std::cout << "Test du réseau chargé : " << std::endl;
    std::vector<double> test = {1.0, 0.0};
    std::cout << "1,0 -> " << nn2.predict(test)[0] << std::endl;

    nn.export_graphviz("reseau_xor.dot");
    return 0;
}