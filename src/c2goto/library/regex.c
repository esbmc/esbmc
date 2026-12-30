#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <regex.h>
#  include <string.h>

void __VERIFIER_nondet_memory(void *mem, size_t size);

/* Patterns are not interpreted: each can be refused, and match any string. */
int regcomp(
  regex_t *__restrict regex,
  const char *__restrict pattern,
  int flags)
{
__ESBMC_HIDE:;
  regex_t any;
  // Each pair of parentheses is a subexpression.
  __ESBMC_assume(any.re_nsub <= strlen(pattern) / 2);
  *regex = any;
  int error = nondet_int();
  __ESBMC_assume(error >= 0);
  return error;
}

int regexec(
  const regex_t *__restrict regex,
  const char *__restrict string,
  size_t count,
  regmatch_t *__restrict match,
  int flags)
{
__ESBMC_HIDE:;
  size_t length = strlen(string);
  int error = nondet_int();
  __ESBMC_assume(error >= 0);
  // MATCH can be null for a pattern compiled with REG_NOSUB.
  if (error || !match)
    return error;
  for (size_t i = 0; i < count; i++)
  {
    regmatch_t part;
    if (i > regex->re_nsub || (i && nondet_bool()))
      part.rm_so = part.rm_eo = -1;
    else
      __ESBMC_assume(
        part.rm_so >= 0 && part.rm_so <= part.rm_eo && part.rm_eo <= length);
    match[i] = part;
  }
  return 0;
}

size_t regerror(
  int error,
  const regex_t *__restrict regex,
  char *__restrict text,
  size_t size)
{
__ESBMC_HIDE:;
  size_t needed = nondet_ulong();
  __ESBMC_assume(needed >= 1);
  if (size)
  {
    __VERIFIER_nondet_memory(text, size);
    text[(needed < size ? needed : size) - 1] = 0;
  }
  return needed;
}

void regfree(regex_t *regex)
{
__ESBMC_HIDE:;
}
#endif
