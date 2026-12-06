/* Each caller's loop calls fill after fill's own loop was cut, so the havoc
 * intrinsic must be in function_map even without the C library. */
void fill(char *buf)
{
  unsigned i = 0;
  __ESBMC_loop_invariant(i <= 4);
  while (i < 4)
  {
    buf[i] = 1;
    ++i;
  }
}
void aaa(char *b)
{
  unsigned j = 0;
  __ESBMC_loop_invariant(j <= 2);
  while (j < 2)
  {
    fill(b);
    ++j;
  }
}
void zzz(char *b)
{
  unsigned j = 0;
  __ESBMC_loop_invariant(j <= 2);
  while (j < 2)
  {
    fill(b);
    ++j;
  }
}
void yyy(char *b)
{
  unsigned j = 0;
  __ESBMC_loop_invariant(j <= 2);
  while (j < 2)
  {
    fill(b);
    ++j;
  }
}
int main(void)
{
  char b[4] = {0, 0, 0, 0};
  aaa(b);
  zzz(b);
  yyy(b);
  return 0;
}
