/* entry_never_met with an outer loop that runs forever once entered. An
 * execution that skips it ends, which must not refute that. */
unsigned nondet_uint(void);
char a[1000];

int main(void)
{
  unsigned i = 0, n = 1000, j = nondet_uint();
  while (j != 0)
  {
    while (i < n && a[i] != 0)
      i++;
    j = j < 5000 ? j + 1 : 1;
  }
  return 0;
}
