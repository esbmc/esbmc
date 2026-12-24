/* A violation at k = 3 settles its own row only: rd(4) is still ahead. */
_Bool nondet_bool(void);
int a[4];

int rd(int i)
{
  return a[i];
}

int main(void)
{
  rd(0);
  int i = 0;
  while (nondet_bool())
  {
    __ESBMC_assert(i != 2, "i stays off 2");
    if (i == 6)
      rd(4);
    i++;
  }
  return 0;
}
