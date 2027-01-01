#pragma pack(push, 2)
struct S
{
  int i;
  char c[18];
  int j;
};
#pragma pack(pop)
struct __attribute__((packed)) P
{
  int i;
  char c[18];
  int j;
};

bool nondet_bool();

template <class T>
void check()
{
  try
  {
    throw T();
  }
  catch (T &e)
  {
    int *p = &e.i;
    *p = 2;
    p = &e.j; // at offset 22
    *p = 3;
  }
}

int main()
{
  if (nondet_bool())
    check<S>();
  else
    check<P>();
}
