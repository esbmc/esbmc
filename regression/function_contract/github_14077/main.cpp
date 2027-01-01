int g;

int parse(int v)
{
  if (v < 0)
    throw 1;
  return v;
}

// Never leaves by an exception: it has a handler of its own.
int parse_or_zero(int v)
{
  __ESBMC_ensures(__ESBMC_return_value >= 0);
  try
  {
    return parse(v);
  }
  catch (int)
  {
    return 0;
  }
}

// Does not throw for what `requires` allows.
int parse_valid(int v)
{
  __ESBMC_requires(v >= 0);
  __ESBMC_assigns(g);
  __ESBMC_ensures(g == v);
  g = parse(v);
  return g;
}

int main()
{
  int v = nondet_int();
  parse_or_zero(v);
  if (v >= 0)
    parse_valid(v);
  return 0;
}
