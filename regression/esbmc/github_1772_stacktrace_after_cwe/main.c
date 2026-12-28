int nondet_int(void);

int increment(int x)
{
  return x + 1;
}

int main()
{
  int x = nondet_int();
  return increment(x);
}
