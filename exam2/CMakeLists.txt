cmake_minimum_required(VERSION 3.10)
project(green_ball_detect)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

add_executable(green_ball_detect main.cpp)
target_link_libraries(green_ball_detect ${OpenCV_LIBS})
