/* Issue #13101: two assertions with an empty message at one position are two
 * properties. The first holds and the second fails. */
int nondet_int(void);
#define TWICE(c, msg)                                                          \
  do                                                                           \
  {                                                                            \
    __ESBMC_assert(c, msg);                                                    \
    ++i;                                                                       \
    __ESBMC_assert(c, msg);                                                    \
  } while (0)

int main(void)
{
  int i = nondet_int();
  __ESBMC_assume(i >= 0 && i < 4);
  TWICE(i < 4, "");
}
