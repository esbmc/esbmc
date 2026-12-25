/* GitHub #13310: the loop reassigns p through its address. */
int main()
{
  int a = 0, b = 0, i = 0;
  int *p = &a;
  int **pp = &p;
  __ESBMC_loop_invariant(0 <= i && i <= 3);
  while (i < 3)
  {
    *pp = &b;
    *p = 5;
    i++;
  }
  __ESBMC_assert(b == 0, "b untouched");
}
