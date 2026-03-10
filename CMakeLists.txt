cmake_minimum_required(VERSION 3.25)

if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

project(MyNNEngine VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ------------------------------------------------------------------
# Core Library (nn_core) - Version Header-Only
# ------------------------------------------------------------------
# Puisque tu n'as que des .hpp, on utilise INTERFACE
add_library(nn_core INTERFACE)

# On définit où sont les headers pour que les autres cibles les trouvent
target_include_directories(nn_core INTERFACE 
    ${CMAKE_CURRENT_SOURCE_DIR}/source
)

# ------------------------------------------------------------------
# Python Bindings (my_nn_engine)
# ------------------------------------------------------------------
option(BUILD_PYTHON "Build Python module" ON)

if(BUILD_PYTHON)
    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
    
    include(FetchContent)
    FetchContent_Declare(
      pybind11
      GIT_REPOSITORY https://github.com/pybind/pybind11.git
      GIT_TAG v2.11.1
    )
    FetchContent_MakeAvailable(pybind11)

    # Création du module Python à partir de ton fichier de binding
    # Assure-toi que source/bindings.cpp existe bien !
    pybind11_add_module(my_nn_engine source/bindings.cpp)
    
    # On lie le module au core (pour les includes)
    target_link_libraries(my_nn_engine PRIVATE nn_core)
endif()

# ------------------------------------------------------------------
# Exécutable C++ (nn_tester)
# ------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/source/main.cpp")
    add_executable(nn_tester source/main.cpp)
    target_link_libraries(nn_tester PRIVATE nn_core)
endif()