##
## EPITECH PROJECT, 2026
## my_torch
## File description:
## Makefile
##

CXX			=	g++
CXXFLAGS	=	-std=c++20 -Wall -Wextra -Werror -O2 -Iincludes

ANALYZER	=	my_torch_analyzer
GENERATOR	=	my_torch_generator

COMMON_SRC	=	src/parsing/StringUtils.cpp		\
				src/parsing/Label.cpp			\
				src/parsing/Fen.cpp				\
				src/parsing/Dataset.cpp			\
				src/parsing/Config.cpp			\
				src/parsing/AnalyzerArgs.cpp	\
				src/parsing/GeneratorArgs.cpp

ANALYZER_SRC	=	src/analyzer/main.cpp
GENERATOR_SRC	=	src/generator/main.cpp

COMMON_OBJ		=	$(COMMON_SRC:.cpp=.o)
ANALYZER_OBJ	=	$(ANALYZER_SRC:.cpp=.o)
GENERATOR_OBJ	=	$(GENERATOR_SRC:.cpp=.o)

all: $(ANALYZER) $(GENERATOR)

$(ANALYZER): $(COMMON_OBJ) $(ANALYZER_OBJ)
	$(CXX) -o $@ $^

$(GENERATOR): $(COMMON_OBJ) $(GENERATOR_OBJ)
	$(CXX) -o $@ $^

clean:
	rm -f $(COMMON_OBJ) $(ANALYZER_OBJ) $(GENERATOR_OBJ)

fclean: clean
	rm -f $(ANALYZER) $(GENERATOR)

re: fclean all

.PHONY: all clean fclean re
