struct B
{
  virtual void f(int n)
  {
    if (n)
      f(n - 1);
  }
  virtual void g(int n)
  {
    if (n)
      h(n - 1);
  }
  virtual void h(int n)
  {
    if (n)
      g(n - 1);
  }
};

int main()
{
  B b;
  b.f(2);
  b.g(3);
  return 0;
}
