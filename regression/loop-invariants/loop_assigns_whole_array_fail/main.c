/* Naming `buf` whole grants nothing outside it: the write to `other` is
 * still a frame violation. */
int main()
{
  unsigned char buf[8];
  unsigned char other[8];
  unsigned i;

  __ESBMC_loop_assigns(i, buf);
  __ESBMC_loop_invariant(i <= 4);
  for (i = 0; i < 4; i++)
  {
    buf[i] = i;
    other[1] = i;
  }
  return 0;
}
