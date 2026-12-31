#include <assert.h>
#include <regex.h>
#include <string.h>

int main()
{
  const char *text = "key=value";
  regex_t regex;
  regmatch_t match[2];
  char reason[16];
  int error = regcomp(&regex, "(.*)=", REG_EXTENDED);
  if (error)
  {
    regerror(error, &regex, reason, sizeof(reason));
    assert(strlen(reason) < sizeof(reason));
    return 1;
  }
  assert(regex.re_nsub <= 2);
  if (!regexec(&regex, text, 2, match, 0))
  {
    assert(match[0].rm_so >= 0 && match[0].rm_so <= match[0].rm_eo);
    assert(match[0].rm_eo <= 9);
    assert(match[1].rm_so == -1 || text[match[1].rm_so] != 'x');
  }
  regfree(&regex);
}
