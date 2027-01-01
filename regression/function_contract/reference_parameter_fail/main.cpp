void set(int &r, int &s)
{
  __ESBMC_assigns(r);
  __ESBMC_ensures(r == 1); /* false if r and s are one object */
  r = 1;
  s = 2; /* not in the assigns clause */
}

int main()
{
  return 0;
}
