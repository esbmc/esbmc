#include <assert.h>
#include <regex.h>

int main()
{
  regex_t regex;
  regmatch_t match[1] = {{0, 0}};
  if (regcomp(&regex, "b", 0))
    return 1;
  if (!regexec(&regex, "abc", 1, match, 0))
    assert(match[0].rm_eo == 0);
}
