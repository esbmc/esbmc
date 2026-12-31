/* The step is disabled for the address d holds; the forward condition proves
   this. */

int main(void)
{
  int x = 0;
  double d;
  *(int **)&d = &x;
  for (int i = 0; i < 3; i++)
  {
    int *q = *(int **)&d;
    if (*q < 10)
      *q = *q + 1;
    *(int **)&d = q;
  }
  __ESBMC_assert(x <= 5, "bounded");
  return 0;
}
