#pragma pack(push, 2)
struct s
{
  int a[2];
};
union u
{
  int a[2];
};
#pragma pack(pop)

struct s f(void)
{
  struct s v = {{1, 2}};
  return v;
}

union u g(void)
{
  union u v = {{4, 5}};
  return v;
}

int get_s(const int *p)
{
  return *p;
}

int get_u(const int *p)
{
  return *p;
}

int main(void)
{
  // A temporary is only 2-aligned, like a declared object of its type
  get_s(f().a);
  get_u(g().a);
}
