/* The step cannot give d back the address it holds, so it must not drop the
   write through q and prove this ahead of the base case. */
int nondet_int(void);

int main(void)
{
  int x = 0;
  double d;
  *(int **)&d = &x;
  while (nondet_int())
  {
    int *q = *(int **)&d;
    if (*q < 10)
      *q = *q + 1;
    *(int **)&d = q;
  }
  __ESBMC_assert(x <= 5, "bounded");
  return 0;
}
