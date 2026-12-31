/* The trace shows only the first elements of a large array, but a witness
   needs all of them. */
int main(void)
{
  char a[70000];
  __ESBMC_assert(a[69998] != 5 || a[69999] != 7, "last");
  return 0;
}
