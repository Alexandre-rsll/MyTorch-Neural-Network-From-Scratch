/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Config
*/

#include "parsing/Config.hpp"
#include "parsing/Fen.hpp"
#include "parsing/Label.hpp"
#include "parsing/ParseError.hpp"
#include "parsing/StringUtils.hpp"

#include <charconv>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace mytorch {

namespace {

void require(bool condition, const std::string &message)
{
    if (!condition)
        throw ParseError(message);
}

long long toInt(std::string_view value, const std::string &key)
{
    const auto number = utils::parseInt(value);
    require(number.has_value(), key + " must be an integer, got '" + std::string(value) + "'");
    return *number;
}

double toDouble(std::string_view value, const std::string &key)
{
    const auto number = utils::parseDouble(value);
    require(number.has_value(), key + " must be a number, got '" + std::string(value) + "'");
    return *number;
}

template <typename Enum>
using Choices = std::vector<std::pair<std::string_view, Enum>>;

// Une seule table par enum, partagee par la lecture et l'ecriture de la config
const Choices<Activation> &activationChoices()
{
    static const Choices<Activation> choices = {
        {"relu", Activation::Relu},
        {"leaky_relu", Activation::LeakyRelu},
        {"tanh", Activation::Tanh},
        {"sigmoid", Activation::Sigmoid},
    };
    return choices;
}

const Choices<WeightInit> &weightInitChoices()
{
    static const Choices<WeightInit> choices = {
        {"he", WeightInit::He},
        {"xavier", WeightInit::Xavier},
        {"lecun", WeightInit::LeCun},
    };
    return choices;
}

const Choices<OptimizerType> &optimizerChoices()
{
    static const Choices<OptimizerType> choices = {
        {"sgd", OptimizerType::Sgd},
        {"momentum", OptimizerType::Momentum},
        {"adam", OptimizerType::Adam},
    };
    return choices;
}

const Choices<ClassWeights> &classWeightsChoices()
{
    static const Choices<ClassWeights> choices = {
        {"none", ClassWeights::None},
        {"balanced", ClassWeights::Balanced},
    };
    return choices;
}

const Choices<Encoding> &encodingChoices()
{
    static const Choices<Encoding> choices = {
        {"onehot", Encoding::OneHot},
        {"king_relative", Encoding::KingRelative},
    };
    return choices;
}

double toUnitInterval(std::string_view value, const std::string &key)
{
    const double number = toDouble(value, key);

    require(number >= 0.0 && number < 1.0, key + " must be in [0, 1)");
    return number;
}

template <typename Enum>
std::string_view enumName(Enum value, const Choices<Enum> &choices)
{
    for (const auto &[name, item] : choices) {
        if (item == value)
            return name;
    }
    throw std::invalid_argument("config: enum value without a name");
}

// Plus courte ecriture qui redonne exactement le meme double a la relecture
std::string formatDouble(double value)
{
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);

    return std::string(buffer, result.ptr);
}

template <typename Enum>
Enum toEnum(std::string_view value, const std::string &key, const Choices<Enum> &choices)
{
    std::string allowed;

    for (const auto &[name, item] : choices) {
        if (name == value)
            return item;
        allowed += (allowed.empty() ? "" : ", ") + std::string(name);
    }
    throw ParseError(key + " must be one of: " + allowed + ", got '" + std::string(value) + "'");
}

std::vector<std::size_t> toLayers(std::string_view value)
{
    std::vector<std::size_t> layers;

    for (const auto field : utils::split(value, ',')) {
        const long long size = toInt(utils::trim(field), "every layer size");
        require(size >= 1, "every layer needs at least one neuron");
        layers.push_back(static_cast<std::size_t>(size));
    }
    return layers;
}

void setAugment(NetworkConfig &config, std::string_view value)
{
    if (value == "none")
        return;
    for (const auto field : utils::split(value, ',')) {
        const std::string_view name = utils::trim(field);
        bool &enabled = name == "color_flip" ? config.augmentColorFlip : config.augmentMirrorFiles;

        require(name == "color_flip" || name == "mirror_files",
            "augment must be none or a list of color_flip, mirror_files, got '" + std::string(name) + "'");
        require(!enabled, "augment lists '" + std::string(name) + "' twice");
        enabled = true;
    }
}

std::string augmentToString(const NetworkConfig &config)
{
    if (config.augmentColorFlip && config.augmentMirrorFiles)
        return "color_flip,mirror_files";
    if (config.augmentColorFlip)
        return "color_flip";
    if (config.augmentMirrorFiles)
        return "mirror_files";
    return "none";
}

using Setter = std::function<void(NetworkConfig &, std::string_view)>;

const std::map<std::string, Setter, std::less<>> &setters()
{
    static const std::map<std::string, Setter, std::less<>> table = {
        {"encoding", [](NetworkConfig &c, std::string_view v) {
            c.encoding = toEnum(v, "encoding", encodingChoices());
        }},
        {"layers", [](NetworkConfig &c, std::string_view v) { c.layers = toLayers(v); }},
        {"hidden_activation", [](NetworkConfig &c, std::string_view v) {
            c.hiddenActivation = toEnum(v, "hidden_activation", activationChoices());
        }},
        {"weight_init", [](NetworkConfig &c, std::string_view v) {
            c.weightInit = toEnum(v, "weight_init", weightInitChoices());
        }},
        {"optimizer", [](NetworkConfig &c, std::string_view v) {
            c.optimizer = toEnum(v, "optimizer", optimizerChoices());
        }},
        {"learning_rate", [](NetworkConfig &c, std::string_view v) {
            c.learningRate = toDouble(v, "learning_rate");
            require(c.learningRate > 0.0, "learning_rate must be > 0");
        }},
        {"lr_decay", [](NetworkConfig &c, std::string_view v) {
            c.lrDecay = toDouble(v, "lr_decay");
            require(c.lrDecay > 0.0 && c.lrDecay <= 1.0, "lr_decay must be in (0, 1]");
        }},
        {"momentum", [](NetworkConfig &c, std::string_view v) { c.momentum = toUnitInterval(v, "momentum"); }},
        {"beta1", [](NetworkConfig &c, std::string_view v) { c.beta1 = toUnitInterval(v, "beta1"); }},
        {"beta2", [](NetworkConfig &c, std::string_view v) { c.beta2 = toUnitInterval(v, "beta2"); }},
        {"class_weights", [](NetworkConfig &c, std::string_view v) {
            c.classWeights = toEnum(v, "class_weights", classWeightsChoices());
        }},
        {"epochs", [](NetworkConfig &c, std::string_view v) {
            const long long epochs = toInt(v, "epochs");
            require(epochs >= 1, "epochs must be >= 1");
            c.epochs = static_cast<std::size_t>(epochs);
        }},
        {"batch_size", [](NetworkConfig &c, std::string_view v) {
            const long long batchSize = toInt(v, "batch_size");
            require(batchSize >= 1, "batch_size must be >= 1");
            c.batchSize = static_cast<std::size_t>(batchSize);
        }},
        {"l2", [](NetworkConfig &c, std::string_view v) {
            c.l2 = toDouble(v, "l2");
            require(c.l2 >= 0.0, "l2 must be >= 0");
        }},
        {"weight_decay", [](NetworkConfig &c, std::string_view v) {
            c.weightDecay = toDouble(v, "weight_decay");
            require(c.weightDecay >= 0.0, "weight_decay must be >= 0");
        }},
        {"dropout", [](NetworkConfig &c, std::string_view v) { c.dropout = toUnitInterval(v, "dropout"); }},
        {"augment", setAugment},
        {"validation_split", [](NetworkConfig &c, std::string_view v) {
            c.validationSplit = toUnitInterval(v, "validation_split");
        }},
        {"patience", [](NetworkConfig &c, std::string_view v) {
            const long long patience = toInt(v, "patience");
            require(patience >= 0, "patience must be >= 0");
            c.patience = static_cast<std::size_t>(patience);
        }},
        {"seed", [](NetworkConfig &c, std::string_view v) {
            const long long seed = toInt(v, "seed");
            require(seed >= 0 && seed <= std::numeric_limits<unsigned>::max(), "seed must be a positive 32-bit integer");
            c.seed = static_cast<unsigned>(seed);
        }},
    };
    return table;
}

void validate(const NetworkConfig &config)
{
    require(!config.layers.empty(), "missing required key 'layers'");
    require(config.layers.size() >= 2, "layers needs at least an input and an output layer");
    const std::size_t inputs = encodingSize(config.encoding);

    require(config.layers.front() == inputs,
        "the input layer must have " + std::to_string(inputs) + " neurons (size of the "
            + std::string(enumName(config.encoding, encodingChoices())) + " encoding), got "
            + std::to_string(config.layers.front()));
    require(config.layers.back() == NB_LABELS,
        "the output layer must have " + std::to_string(NB_LABELS) + " neurons (one per label), got "
            + std::to_string(config.layers.back()));
}

} // namespace

NetworkConfig parseConfig(std::istream &in, const std::string &sourceName)
{
    NetworkConfig config;
    std::set<std::string, std::less<>> seenKeys;
    std::string line;
    std::size_t lineNumber = 0;

    while (std::getline(in, line)) {
        ++lineNumber;
        std::string_view content = line;
        content = utils::trim(content.substr(0, content.find('#')));
        if (content.empty())
            continue;
        try {
            const std::size_t equal = content.find('=');
            require(equal != std::string_view::npos, "expected 'key=value', got '" + std::string(content) + "'");
            const std::string_view key = utils::trim(content.substr(0, equal));
            const std::string_view value = utils::trim(content.substr(equal + 1));
            require(!key.empty(), "missing key before '='");
            require(!value.empty(), "missing value for '" + std::string(key) + "'");

            const auto setter = setters().find(key);
            require(setter != setters().end(), "unknown key '" + std::string(key) + "'");
            require(seenKeys.insert(std::string(key)).second, "key '" + std::string(key) + "' given twice");
            setter->second(config, value);
        } catch (const ParseError &error) {
            throw ParseError(sourceName + ":" + std::to_string(lineNumber) + ": " + error.what());
        }
    }
    if (in.bad())
        throw ParseError("error while reading '" + sourceName + "'");
    try {
        validate(config);
    } catch (const ParseError &error) {
        throw ParseError(sourceName + ": " + error.what());
    }
    return config;
}

NetworkConfig loadConfig(const std::string &path)
{
    std::ifstream file(path);

    if (!file)
        throw ParseError("cannot open '" + path + "'");
    return parseConfig(file, path);
}

void writeConfig(std::ostream &out, const NetworkConfig &config)
{
    out << "encoding=" << enumName(config.encoding, encodingChoices()) << "\nlayers=";
    for (std::size_t i = 0; i < config.layers.size(); ++i)
        out << (i ? "," : "") << config.layers[i];
    out << "\nhidden_activation=" << enumName(config.hiddenActivation, activationChoices())
        << "\nweight_init=" << enumName(config.weightInit, weightInitChoices())
        << "\noptimizer=" << enumName(config.optimizer, optimizerChoices())
        << "\nlearning_rate=" << formatDouble(config.learningRate)
        << "\nlr_decay=" << formatDouble(config.lrDecay)
        << "\nmomentum=" << formatDouble(config.momentum)
        << "\nbeta1=" << formatDouble(config.beta1)
        << "\nbeta2=" << formatDouble(config.beta2)
        << "\nepochs=" << config.epochs
        << "\nbatch_size=" << config.batchSize
        << "\nl2=" << formatDouble(config.l2)
        << "\nweight_decay=" << formatDouble(config.weightDecay)
        << "\ndropout=" << formatDouble(config.dropout)
        << "\naugment=" << augmentToString(config)
        << "\nclass_weights=" << enumName(config.classWeights, classWeightsChoices())
        << "\nvalidation_split=" << formatDouble(config.validationSplit)
        << "\npatience=" << config.patience << "\n";
    if (config.seed)
        out << "seed=" << *config.seed << "\n";
}

} // namespace mytorch
