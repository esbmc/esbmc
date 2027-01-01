_Noreturn void done(void);

void f(int n)
{
  if (n == 0)
    done();
  f(n - 1);
}

int main(void)
{
  f(20);
}
