/* esbmc/esbmc#13209: rd(0) is discharged at every k, but rd(4) violates the
   upper bound at k = 7, past --max-k-step. */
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
    if (i == 6)
      rd(4);
    i++;
  }
  return 0;
}
