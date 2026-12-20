int nondet_int(void);
char nondet_char(void);
void __VERIFIER_error(void);

struct MainController
{
  int value;
  int step_1_presses;
  int step_2_presses;
};

void init(struct MainController *this)
{
  this->value = 0;
  this->step_1_presses = 0;
  this->step_2_presses = 0;
}

void step_1(struct MainController *this)
{
  if (this->step_1_presses < 5)
    this->step_1_presses++;
  if (this->step_1_presses == 5)
    this->value = 1;
}

void step_2(struct MainController *this)
{
  this->step_2_presses++;
}

int main()
{
  struct MainController c;
  init(&c);
  while (nondet_int())
  {
    char option = nondet_char();
    if (option == 1)
      step_1(&c);
    if (option == 2)
      step_2(&c);
    if (c.value == 1 && c.step_1_presses < 5)
      __VERIFIER_error();
  }
  return 0;
}
