/* GitHub #13354: the loop changes p by storing an integer through a cast of
 * its address. */
int main()
{
  int a[2] = {0}, b[2] = {0};
  int *p = a;
  int **pp = &p;
  int i = 0;
  __ESBMC_loop_invariant(0 <= i && i <= 3);
  while (i < 3)
  {
    *(unsigned long *)pp = (unsigned long)&b[1];
    *p = 5;
    i++;
  }
  __ESBMC_assert(b[1] == 0, "b");
}
