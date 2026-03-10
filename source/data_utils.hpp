#pragma once

#include <vector>

struct DataUtils
{
    // Normalisation Min-Max : ramène une valeur entre 0 et 1
    static double normalize(double x, double min, double max)
    {
        if (max == min)
            return 0.0;
        return (x - min) / (max - min);
    }

    // One-Hot Encoding pour le multiclasse (ex: Iris)
    static std::vector<double> one_hot(int label, int num_classes)
    {
        std::vector<double> target(num_classes, 0.0);
        if (label >= 0 && label < num_classes)
            target[label] = 1.0;
        return target;
    }
};