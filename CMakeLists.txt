cmake_minimum_required(VERSION 3.25) # Requis pour un bon support de C++23
project(MonProjetCpp23 VERSION 1.0 LANGUAGES CXX)

# 1. Configuration du standard C++23
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF) # Utilise -std=c++23 au lieu de -std=gnu++23

# 2. Collecte des sources
# On utilise file(GLOB ...) pour la simplicité, mais liste-les manuellement 
# si le projet devient très gros pour éviter des problèmes de cache CMake.
file(GLOB_RECURSE SOURCES "source/*.cpp")

# 3. Création de l'exécutable
add_executable(${PROJECT_NAME} ${SOURCES})

# 4. Configuration des options GCC (Warnings et sécurité)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(${PROJECT_NAME} PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Wshadow
        -Wnon-virtual-dtor
        -Wunused
        -fstack-protector-strong
    )
endif()

# 5. Dossiers d'inclusion (si tu as des .hpp dans un dossier 'include')
target_include_directories(${PROJECT_NAME} PRIVATE source)