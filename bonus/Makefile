##
## EPITECH PROJECT, 2026
## my_torch
## File description:
## Makefile
##

CXX			=	g++
ARCH		?=
CXXFLAGS	=	-std=c++20 -Wall -Wextra -Werror -O3 -fno-math-errno -Iincludes -isystem ../lib/eigen -DEIGEN_MPL2_ONLY $(ARCH) -pthread
LDFLAGS		=	-pthread

ANALYZER	=	my_torch_analyzer
GENERATOR	=	my_torch_generator

COMMON_SRC	=	src/parsing/StringUtils.cpp		\
				src/parsing/Label.cpp			\
				src/parsing/Fen.cpp				\
				src/parsing/Dataset.cpp			\
				src/parsing/Config.cpp			\
				src/parsing/AnalyzerArgs.cpp	\
				src/parsing/GeneratorArgs.cpp

ANALYZER_SRC	=	src/analyzer/main.cpp			\
				src/analyzer/Batch.cpp			\
				src/analyzer/Train.cpp			\
				src/analyzer/Predict.cpp
GENERATOR_SRC	=	src/generator/main.cpp

NN_SRC		=	src/nn/Tensor.cpp			\
				src/nn/Dense.cpp			\
				src/nn/Activations.cpp		\
				src/nn/Init.cpp				\
				src/nn/SoftmaxCrossEntropy.cpp	\
				src/nn/SGD.cpp				\
				src/nn/Momentum.cpp			\
				src/nn/Adam.cpp				\
				src/nn/OptimizerFactory.cpp	\
				src/nn/Network.cpp			\
				src/nn/Dropout.cpp			\
				src/nn/EarlyStopping.cpp	\
				src/nn/Trainer.cpp			\
				src/nn/NetworkIO.cpp	\
				src/nn/ThreadPool.cpp

COMMON_OBJ		=	$(COMMON_SRC:.cpp=.o)
ANALYZER_OBJ	=	$(ANALYZER_SRC:.cpp=.o)
GENERATOR_OBJ	=	$(GENERATOR_SRC:.cpp=.o)
NN_OBJ			=	$(NN_SRC:.cpp=.o)

all: $(ANALYZER) $(GENERATOR)

$(ANALYZER): $(COMMON_OBJ) $(NN_OBJ) $(ANALYZER_OBJ)
	$(CXX) -o $@ $^ $(LDFLAGS)

$(GENERATOR): $(COMMON_OBJ) $(NN_OBJ) $(GENERATOR_OBJ)
	$(CXX) -o $@ $^ $(LDFLAGS)

clean:
	rm -f $(COMMON_OBJ) $(NN_OBJ) $(ANALYZER_OBJ) $(GENERATOR_OBJ)

fclean: clean
	rm -f $(ANALYZER) $(GENERATOR)

re: fclean all

.PHONY: all clean fclean re
