void foo(int *p)
{
  if (p)
    *p = 1;
}

int main()
{
  int v;
  foo(&v);
}
