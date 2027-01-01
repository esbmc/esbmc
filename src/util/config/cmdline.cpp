#include <boost/program_options/parsers.hpp>
#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
#include <sstream>

#include <stdexcept>
#include <string>
#include <util/config/cmdline.h>
#include <util/message/message.h>
#include <util/config/config_file.h>

#ifdef _WIN32
#  define HOME_ENV_NAME "USERPROFILE"
#  define DEFAULT_CONFIG_PATH "%userprofile%\\esbmc.toml"
#  include <windows.h>
#elifdef __APPLE__
#  define HOME_ENV_NAME "HOME"
#  define DEFAULT_CONFIG_PATH "~/.config/esbmc.toml"
#  include <sys/ttycom.h> // TIOCGWINSZ, struct winsize
#  include <unistd.h>     // STDERR_FILENO
// ioctl() is declared in <sys/ioctl.h>, but that header chain includes
// net/if_var.h which defines 'struct if_data', conflicting with ESBMC's
// class if_data in irep2_expr.h (pulled in via the precompiled header).
extern "C" int ioctl(int, unsigned long, ...);
#else
#  define HOME_ENV_NAME "HOME"
#  define DEFAULT_CONFIG_PATH "~/.config/esbmc.toml"
#  include <sys/ioctl.h>
#  include <unistd.h>
#endif

static unsigned get_terminal_width()
{
  unsigned width = 0;
#ifdef _WIN32
  CONSOLE_SCREEN_BUFFER_INFO csbi;
  if (GetConsoleScreenBufferInfo(GetStdHandle(STD_ERROR_HANDLE), &csbi))
    width = csbi.srWindow.Right - csbi.srWindow.Left + 1;
#else
  struct winsize w;
  if (ioctl(STDERR_FILENO, TIOCGWINSZ, &w) == 0)
    width = w.ws_col;
#endif
  return std::max(width, 80u);
}

/* Parses 's' according to a simple interpretation of shell rules, taking only
 * whitespace and the characters ', " and \ into account. */
static std::vector<std::string>
simple_shell_unescape(const char *s, const char *var)
{
  static const char WHITE[] = " \t\r\n\f\v";

  if (!s)
    return {};
  std::vector<std::string> split;
  while (*s)
  {
    /* skip white-space */
    while (*s && strchr(WHITE, *s))
      s++;
    if (!*s)
      break;
    std::string arg;
    enum : char
    {
      NONE = 0,
      DQUOT = '"',
      SQUOT = '\'',
      ESC = '\\',
    } mode = NONE;
    while (*s)
    {
      switch (mode)
      {
      case NONE:
        /* white-space delimits strings */
        if (strchr(WHITE, *s))
          goto done;
        /* special chars in this mode */
        switch (*s)
        {
        case '\'':
          mode = SQUOT;
          s++;
          continue;
        case '"':
          mode = DQUOT;
          s++;
          continue;
        case '\\':
          /* skip first backslash */
          mode = ESC;
          s++;
          if (!*s)
            goto done;
          mode = NONE;
          break;
        }
        break;
      case SQUOT:
        /* the only special char in single-quote mode is ' */
        switch (*s)
        {
        case '\'':
          mode = NONE;
          s++;
          continue;
        }
        break;
      case DQUOT:
        /* special chars in double-quote mode */
        switch (*s)
        {
        case '"':
          mode = NONE;
          s++;
          continue;
        case '\\':
          mode = ESC;
          if (!s[1])
            goto done;
          mode = DQUOT;
          if (strchr("\\\"", s[1]))
            s++;
          break;
        }
        break;
      case ESC:
        log_error("Arrived at an unreachable place");
        abort();
      }
      arg.push_back(*s++);
    }
  done:
    if (mode)
    {
      log_warning(
        "cannot parse environment variable {}: unfinished {}, ignoring...",
        var,
        fmt::underlying(mode));
      return {};
    }
    split.emplace_back(std::move(arg));
  }
  return split;
}

cmdlinet::cmdlinet()
  : m_term_width(get_terminal_width()),
    cmdline_options(m_term_width, m_term_width / 2)
{
}

cmdlinet::~cmdlinet()
{
  clear();
}

void cmdlinet::clear()
{
  vm.clear();
  args.clear();
  options_map.clear();
}

bool cmdlinet::isset(const char *option) const
{
  return vm.contains(option);
}

void cmdlinet::set(
  const std::string &option,
  const boost::any &value,
  std::list<std::string> text)
{
  vm.erase(option);
  vm.emplace(option, boost::program_options::variable_value(value, false));
  options_map[option] = std::move(text);
}

const std::list<std::string> &cmdlinet::get_values(const char *option) const
{
  cmdlinet::options_mapt::const_iterator value = options_map.find(option);
  assert(value != options_map.end());
  return value->second;
}

const char *cmdlinet::getval(const char *option) const
{
  cmdlinet::options_mapt::const_iterator value = options_map.find(option);
  if (value == options_map.end())
    return (const char *)nullptr;
  if (value->second.empty())
    return (const char *)nullptr;
  return value->second.front().c_str();
}

std::string cmdlinet::expand_user(std::string const path) const
{
  std::string result = std::string(path);

  // Case ~. Test the pointer, not an optional wrapping it: an unset variable
  // yields nullptr, and std::optional<std::string> would construct the string
  // from it before the guard runs, which is UB (#6238).
  const char *home_path = std::getenv(HOME_ENV_NAME);
  if (!result.empty() && result[0] == '~' && home_path)
    result.replace(0, 1, home_path);

  return std::filesystem::absolute(result).string();
}

// Returns the config file path if it is located, if config files should not be
// loaded returns a std::nullopt. If a wrong file location is specified, then an
// empty string is returned
std::optional<std::string> cmdlinet::get_config_file_location() const
{
  auto *const envloc = std::getenv("ESBMC_CONFIG_FILE");
  if (envloc)
  {
    // Disabled Case: Check if empty string, in which case we don't return
    // anything.
    const std::string envloc_str = std::string(envloc);
    if (envloc_str.empty())
      return std::nullopt;

    // Load the config file
    const std::string config_path = this->expand_user(envloc_str);
    if (std::filesystem::exists(config_path))
      return config_path;

    // Wrong file returned.
    return "";
  }
  // Load default config file if it exists.
  const std::string config_path = this->expand_user(DEFAULT_CONFIG_PATH);
  if (std::filesystem::exists(config_path))
    return config_path;

  return std::nullopt;
}

/// Warn when a value-taking option consumed a token that names another option:
/// `--witness-output --show-loops` silently makes "--show-loops" the witness
/// path, and the swallowed option never runs (#7525).
static void warn_option_like_values(
  const boost::program_options::parsed_options &parsed,
  const boost::program_options::options_description &desc)
{
  for (const auto &opt : parsed.options)
    for (const std::string &value : opt.value)
    {
      if (!value.starts_with("--"))
        continue;

      /* Approximate, because the parser runs with boost's default style, which
       * includes allow_guessing: `--show-loo` reaches --show-loops, so an exact
       * lookup would let the abbreviated spelling through unwarned. */
      bool names_an_option;
      try
      {
        names_an_option = desc.find_nothrow(value.substr(2), true) != nullptr;
      }
      catch (const boost::program_options::ambiguous_option &)
      {
        /* A prefix several options share. find_nothrow throws rather than
         * returning them, and a value that ambiguous is still option-like. */
        names_an_option = true;
      }

      if (names_an_option)
        log_warning(
          "'--{}' takes a value, so '{}' was read as that value rather than as "
          "an option",
          opt.string_key,
          value);
    }
}

bool cmdlinet::parse(
  int argc,
  const char **argv,
  const struct group_opt_templ *opts)
{
  static std::set<const struct group_opt_templ *> parsed;
  if (!parsed.insert(opts).second)
  {
    log_error("option table parsed more than once");
    return true;
  }

  clear();
  unsigned int i = 0;
  for (; opts[i].groupname != "end"; i++)
  {
    boost::program_options::options_description op_desc(
      opts[i].groupname, m_term_width, m_term_width / 2);
    std::vector<opt_templ> groupoptions = opts[i].options;
    for (std::vector<opt_templ>::iterator it = groupoptions.begin();
         it != groupoptions.end();
         ++it)
    {
      if (!it->type_default_value)
      {
        op_desc.add_options()(it->optstring, it->description);
      }
      else
      {
        op_desc.add_options()(
          it->optstring, it->type_default_value, it->description);
      }
    }
    cmdline_options.add(op_desc);
  }
  std::vector<opt_templ> hidden_group_options = opts[i + 1].options;
  boost::program_options::options_description hidden_cmdline_options;
  for (std::vector<opt_templ>::iterator it = hidden_group_options.begin();
       it != hidden_group_options.end() && it->optstring[0] != '\0';
       ++it)
  {
    if (!it->type_default_value)
    {
      hidden_cmdline_options.add_options()(it->optstring, "");
    }
    else
    {
      hidden_cmdline_options.add_options()(
        it->optstring, it->type_default_value, "");
    }
  }

  boost::program_options::options_description all_cmdline_options;
  all_cmdline_options.add(cmdline_options).add(hidden_cmdline_options);
  boost::program_options::positional_options_description p;
  p.add("input-file", -1);
  try
  {
    // Load commandline parameters (highest priority)
    boost::program_options::parsed_options command_line =
      boost::program_options::command_line_parser(argc, argv)
        .options(all_cmdline_options)
        .positional(p)
        .run();
    warn_option_like_values(command_line, all_cmdline_options);
    boost::program_options::store(command_line, vm);

    // Config file: Check if config file should be loaded, and get location.
    std::optional<std::string> config_path = this->get_config_file_location();

    // Load config file (overridden by command line)
    if (config_path)
    {
      // Check if config path provided is invalid.
      if (config_path->compare("") == 0)
      {
        auto *const envloc = std::getenv("ESBMC_CONFIG_FILE");
        log_error("Config: File not found: {}", envloc);
        return true;
      }

      // Read config file.
      std::ifstream file(config_path.value());
      // File path provided is invalid.
      if (!file)
      {
        log_error("Error while reading config file: {}", config_path.value());
        return true;
      }

      // Load config file
      boost::program_options::store(
        parse_toml_file(file, all_cmdline_options), vm);
    }

    // Load env (lowest priority)
    boost::program_options::parsed_options env_options =
      boost::program_options::command_line_parser(
        simple_shell_unescape(getenv("ESBMC_OPTS"), "ESBMC_OPTS"))
        .options(all_cmdline_options)
        .run();
    warn_option_like_values(env_options, all_cmdline_options);
    boost::program_options::store(env_options, vm);
  }
  // Boost throws program_options errors as boost::wrapexcept<...>, whose
  // typeinfo does not match this translation unit's std::exception across the
  // library boundary, so a catch(std::exception&) misses them: they escaped to
  // main's catch(...), and repeating any option (`--unwind 2 --unwind 2`)
  // reached the user as a mangled boost::wrapexcept type name and nothing
  // else. Catching the boost type keeps what(), which names the offending
  // option. It derives from std::exception, so it has to precede the handler
  // below -- behind it the compiler reports it as already caught.
  catch (const boost::program_options::error &e)
  {
    log_error("Invalid command line: {}", e.what());
    return true;
  }
  catch (std::exception &e)
  {
    log_error("{}", e.what());
    return true;
  }
  catch (...)
  {
    log_error("Invalid command line");
    return true;
  }

  if (vm.contains("input-file"))
    args = vm["input-file"].as<std::vector<std::string>>();

  for (auto &it : vm)
  {
    std::list<std::string> res;
    std::string option_name = it.first;
    const boost::any &value = vm[option_name].value();
    if (const int *v = boost::any_cast<int>(&value))
    {
      res.emplace_front(std::to_string(*v));
    }
    else if (const std::string *v = boost::any_cast<std::string>(&value))
    {
      res.emplace_front(*v);
    }
    else if (
      const std::vector<int> *v = boost::any_cast<std::vector<int>>(&value))
    {
      for (auto iter = v->begin(); iter != v->end(); ++iter)
      {
        res.emplace_front(std::to_string(*iter));
      }
    }
    else
    {
      std::vector<std::string> src =
        vm[option_name].as<std::vector<std::string>>();
      res.assign(src.begin(), src.end());
    }
    std::pair<options_mapt::iterator, bool> result =
      options_map.insert(options_mapt::value_type(option_name, res));
    if (!result.second)
      result.first->second = res;
  }
  for (std::vector<opt_templ>::iterator it = hidden_group_options.begin();
       it != hidden_group_options.end() && it->optstring[0] != '\0';
       ++it)
  {
    if (it->description[0] != '\0' && vm.contains(it->description))
    {
      std::list<std::string> value = get_values(it->description);
      std::pair<options_mapt::iterator, bool> result =
        options_map.insert(options_mapt::value_type(it->optstring, value));
      if (!result.second)
        result.first->second = value;
    }
  }
  return false;
}
