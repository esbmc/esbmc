int g;

int f(int v)
{
  __ESBMC_ensures(g == 1);
  g = 1;
  if (v < 0)
    throw 1;
  return v;
}

int main()
{
  try
  {
    f(-1);
  }
  catch (int)
  {
  }
  return 0;
}
