void __assert_handler(void);

int main(void)
{
  void (*f)(void) = __assert_handler;
  f();
  return 0;
}
