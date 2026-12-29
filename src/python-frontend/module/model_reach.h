#pragma once

#include <nlohmann/json.hpp>
#include <string>
#include <unordered_set>
#include <vector>

namespace model_reach
{
/// The module-level functions of the operational models in `models` that
/// a run may need: those the code of `program` (the entry module and any
/// imported module that is not a model) or of the models outside their
/// functions names, and those their bodies name in turn. A name counts
/// wherever it appears -- read, called, as an attribute of any object or as
/// a string, which getattr reads -- since the converter resolves calls by
/// name. The models' __ESBMC_ helpers count always, and so do the functions
/// the converter calls in place of the program's code (np.array,
/// np.transpose): the converter names those itself.
std::unordered_set<std::string> reachable_functions(
  const std::vector<const nlohmann::json *> &program,
  const std::vector<const nlohmann::json *> &models);
} // namespace model_reach
