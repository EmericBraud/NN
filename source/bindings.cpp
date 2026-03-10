#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "network.hpp"

namespace py = pybind11;

PYBIND11_MODULE(my_nn_engine, m)
{
    py::enum_<Activation>(m, "Activation")
        .value("SIGMOID", Activation::SIGMOID)
        .value("RELU", Activation::RELU)
        .export_values();

    py::class_<Network>(m, "Network")
        .def(py::init<int, int>())
        .def("predict", &Network::predict)
        .def("train", &Network::train)
        .def("evolve", &Network::evolve)
        .def("save", &Network::save)
        .def("load", &Network::load)
        .def("export_graphviz", &Network::export_graphviz)
        .def("get_node_count", &Network::get_node_count)
        // NOUVEAU : permet de synchroniser le LR Python sur le LR C++
        .def("get_lr", &Network::get_lr);
}