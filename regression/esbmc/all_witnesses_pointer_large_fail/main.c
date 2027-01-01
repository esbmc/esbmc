/* The elements the run does not read are inputs too, so there is more than one
   witness, also where the model gives them no value. */
int main(void)
{
  int x;
  int i;
  int *a[1030];
  __ESBMC_assume(i == 1028);
  __ESBMC_assert(a[i] != &x, "pointer");
  return 0;
}
