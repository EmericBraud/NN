cmake_minimum_required(VERSION 3.25)

# Politique pour FetchContent (évite les avertissements sur les téléchargements)
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

project(MyNNEngine VERSION 1.0 LANGUAGES CXX)

# --- 1. CONFIGURATION DU STANDARD C++ ---
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# --- 2. GESTION DU MODE RELEASE (Optimisations) ---
# Si l'utilisateur ne spécifie rien, on force le mode Release pour les performances
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  message(STATUS "Setting build type to 'Release' as none was specified.")
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

# --- 3. FLAGS D'OPTIMISATION DU COMPILATEUR ---
if(MSVC)
    # Optimisations spécifiques à Windows (Visual Studio)
    # /O2: Vitesse, /Oi: Fonctions intrinsèques, /Ot: Favorise la vitesse, /GL: Optimisation globale
    add_compile_options(/O2 /Oi /Ot /GL /MD)
    add_link_options(/LTCG)
else()
    # Optimisations spécifiques à GCC et Clang (Linux / Mac)
    add_compile_options(-O3)             # Optimisation de vitesse maximale
    add_compile_options(-march=native)   # Utilise toutes les instructions de TON CPU (AVX, SSE, etc.)
    add_compile_options(-ffast-math)     # Accélère les calculs flottants (exp, sin, cos)
    add_compile_options(-flto)           # Link Time Optimization au niveau compilation
    add_link_options(-flto)              # Link Time Optimization au niveau lien
endif()

# --- 4. CORE LIBRARY (nn_core) ---
# Bibliothèque d'interface car elle est composée uniquement de headers (.hpp)
add_library(nn_core INTERFACE)
target_include_directories(nn_core INTERFACE 
    ${CMAKE_CURRENT_SOURCE_DIR}/source
)

# --- 5. PYTHON BINDINGS (pybind11) ---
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

    # Création du module Python
    pybind11_add_module(my_nn_engine source/bindings.cpp)
    target_link_libraries(my_nn_engine PRIVATE nn_core)
    
    # Activation de l'optimisation inter-procédurale (LTO) pour le module Python
    include(CheckIPOSupported)
    check_ipo_supported(RESULT ipo_supported OUTPUT error)
    if(ipo_supported)
        set_target_properties(my_nn_engine PROPERTIES INTERPROCEDURAL_OPTIMIZATION ON)
        message(STATUS "LTO/IPO is enabled for my_nn_engine")
    endif()
endif()

# --- 6. EXECUTABLE C++ (nn_tester) ---
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/source/main.cpp")
    add_executable(nn_tester source/main.cpp)
    target_link_libraries(nn_tester PRIVATE nn_core)
    
    # LTO également pour le testeur C++
    if(ipo_supported)
        set_target_properties(nn_tester PROPERTIES INTERPROCEDURAL_OPTIMIZATION ON)
    endif()
endif()