struct A
{
  int h;
};
struct B
{
  int h;
  A t;
};
bool nondet_bool();

int main()
{
  B x{1, {2}};
  B *p = nondet_bool() ? &x : nullptr;
  if ((p->*(&B::t)).h == 2)
    return 1;
  return 0;
}
