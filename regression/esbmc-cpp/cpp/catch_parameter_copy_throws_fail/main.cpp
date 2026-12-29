struct X
{
};

struct C
{
  C()
  {
  }
  C(const C &)
  {
    throw X();
  }
};

int main()
{
  try
  {
    try
    {
      throw C();
    }
    catch (C c)
    {
    }
  }
  catch (X &)
  {
  }
  return 0;
}
