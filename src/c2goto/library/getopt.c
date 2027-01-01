#include <stddef.h>

extern char *optarg;
int optind = 1;

struct option
{
  const char *name;
  int has_arg;
  int *flag;
  int val;
};

/* When an option takes an argument the library points optarg into argv, so
 * modelling that keeps optarg a valid pointer and callers that dereference it
 * (e.g. strlen(optarg)) stay sound.  The return value is nondeterministic so
 * every option branch -- and loop termination via -1 -- stays reachable.
 *
 * optind advances to any index up to argc: a call may stay within a cluster
 * ("-ab"), consume an option-argument, or skip operands.  When the scan ends,
 * glibc permutes argv and moves optind back to the first operand.  As in glibc,
 * a missing option-argument leaves it at argc, and optind == 0 restarts at 1.
 *
 * optarg is always a valid non-NULL argv element (the real library leaves it
 * NULL for options taking no argument), so a program that dereferences optarg
 * for a no-argument option is not flagged.
 *
 * The argument may be attached to its option ("-ofile", "--out=file"), so
 * optarg may also point after the first characters of an element, as long as
 * the string reaches there.  An argv slot beyond --argv-max-args holds an
 * arbitrary pointer, which is not read.  __ESBMC_unroll keeps the loops here
 * independent of --unwind. */
#define __ESBMC_GETOPT_MAX_START 16
#define __ESBMC_GETOPT_MAX_OPTIONS 64

static char *__ESBMC_getopt_argument(char *arg)
{
__ESBMC_HIDE:;
  size_t length = __builtin_object_size(arg, 2);
  if (length < 3 || !__CPROVER_r_ok(arg, length) || arg[0] != '-')
    return arg;
  size_t start;
  size_t i;
  __ESBMC_unroll(__ESBMC_GETOPT_MAX_START);
  for (i = 1; i < __ESBMC_GETOPT_MAX_START && i < length && arg[i] != 0; i++)
    if (start == i)
      return arg + i + 1;
  return arg;
}

static int __ESBMC_getopt(int argc, char *const argv[])
{
__ESBMC_HIDE:;
  unsigned result_index;
  __ESBMC_assume(result_index < argc);
  optarg = __ESBMC_getopt_argument(argv[result_index]);
  int result = nondet_int();
  int first = optind < 1 || result == -1 ? 1 : optind;
  if (optind <= argc && first <= argc)
  {
    int next = nondet_int();
    __ESBMC_assume(next >= first && next <= argc);
    optind = next;
  }
  return result;
}

int getopt(int argc, char *const argv[], const char *optstring)
{
__ESBMC_HIDE:;
  return __ESBMC_getopt(argc, argv);
}

/* getopt_long()/getopt_long_only() behave like getopt() but may also match an
 * entry of the long-option table before its null name.  In a table read to its
 * end, only such a match returns 0: through a non-null flag, or for an entry
 * whose val is 0. */
static int __ESBMC_getopt_long(
  int argc,
  char *const argv[],
  const struct option *longopts,
  int *longindex)
{
__ESBMC_HIDE:;
  _Bool in_range = optind < argc;
  int result = __ESBMC_getopt(argc, argv);
  size_t entries = __builtin_object_size(longopts, 2) / sizeof(struct option);
  size_t options;
  __ESBMC_unroll(__ESBMC_GETOPT_MAX_OPTIONS + 1);
  for (options = 0; options < __ESBMC_GETOPT_MAX_OPTIONS && options < entries &&
                    longopts[options].name != NULL;
       options++)
    ;
  size_t match;
  if (in_range && result != -1 && match < options)
  {
    struct option option = longopts[match];
    if (longindex != NULL)
      *longindex = match;
    if (option.flag == NULL)
      return option.val;
    *option.flag = option.val;
    return 0;
  }
  __ESBMC_assume(
    result != 0 || entries == 0 || options == __ESBMC_GETOPT_MAX_OPTIONS);
  return result;
}

int getopt_long(
  int argc,
  char *const argv[],
  const char *optstring,
  const struct option *longopts,
  int *longindex)
{
__ESBMC_HIDE:;
  return __ESBMC_getopt_long(argc, argv, longopts, longindex);
}

int getopt_long_only(
  int argc,
  char *const argv[],
  const char *optstring,
  const struct option *longopts,
  int *longindex)
{
__ESBMC_HIDE:;
  return __ESBMC_getopt_long(argc, argv, longopts, longindex);
}
