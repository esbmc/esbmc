int *p = 0;
int g = *p;

int main()
{
  __ESBMC_assert(1, "holds");
}
