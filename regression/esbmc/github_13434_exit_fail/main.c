// The loop exits to out, past the assignment that follows its back edge.
int nondet_int(void);

int main(void)
{
  int i, n = 0;
  if (nondet_int())
    goto mid;
  i = 0;
L:
  if (!(i < 3))
    goto out;
  n++;
  i++;
  goto L;
mid:
  n = 100;
out:
  __ESBMC_assert(n != 3, "the loop leaves n at 3");
  return 0;
}
