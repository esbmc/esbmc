/* Infinite arrays with finite rows, as the Solidity frontend emits for
 * mapping(uint => uint[5]) (#12825). */
#define INF __attribute__((annotate("__ESBMC_inf_size")))
INF unsigned m[1][5];
INF unsigned g[1][3][2];
INF _Bool b[1][3];
extern INF unsigned e[1][5];

unsigned nondet_uint(void);
_Bool nondet_bool(void);

int main(void)
{
  unsigned i = nondet_uint(), j = nondet_uint(), k = nondet_uint();
  __ESBMC_assume(i != k && j < 5);
  __ESBMC_assert(m[i][j] == 0, "initial row");

  _Bool write = nondet_bool();
  if (write)
    m[i][j] = 7;
  m[k][j] = 9;
  __ESBMC_assert(m[i][j] == (write ? 7 : 0), "conditional write");
  __ESBMC_assert(m[k][j] == 9, "other row");

  g[i][2][1] = 5;
  g[i][1][1] = 6;
  g[k][2][1] = 8;
  __ESBMC_assert(g[i][2][1] == 5 && g[i][1][1] == 6, "nested row");
  __ESBMC_assert(g[i][2][0] == 0, "nested row, not written");

  b[i][1] = 1;
  __ESBMC_assert(b[i][1] && !b[i][2] && !b[k][1], "bool row");

  unsigned old = e[k][j];
  e[i][j] = old + 1;
  __ESBMC_assert(e[k][j] == old, "unconstrained row");
  return 0;
}
