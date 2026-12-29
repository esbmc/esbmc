/* Issue #13101: each iteration repeats both assertions. A violated one is
 * turned into a SKIP, and its later instances must stay on its own row. */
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
  for (int n = 0; n < 3; ++n)
  {
    int i = nondet_int();
    __ESBMC_assume(i >= 0 && i < 4);
    TWICE(i < 4, "");
  }
}
