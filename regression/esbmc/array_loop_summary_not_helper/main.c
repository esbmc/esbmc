// None of these functions is an assertion helper, so no loop that calls one is
// summarised.
extern void abort(void);
void unknown(void);
void no_body(int cond);
void two_parameters();
int a[4];
int calls;

void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}

void count(void)
{
  calls++;
}

void stop(void)
{
  abort();
}

void (*handler)(void) = reach_error;

void narrower(int cond)
{
  if (!(cond > 1))
  {
    reach_error();
    abort();
  }
}

void counts(int cond)
{
  if (!cond)
  {
    count();
    reach_error();
    abort();
  }
}

void calls_unknown(int cond)
{
  if (!cond)
  {
    unknown();
    reach_error();
    abort();
  }
}

void calls_pointer(int cond)
{
  if (!cond)
  {
    handler();
    abort();
  }
}

void stops_first(int cond)
{
  if (!cond)
  {
    stop();
    reach_error();
    abort();
  }
}

void exits_first(int cond)
{
  if (!cond)
  {
    abort();
    reach_error();
  }
}

void branches(int cond)
{
  if (!cond)
  {
    if (calls)
      reach_error();
    abort();
  }
}

void two(int cond, int other)
{
  if (!cond)
  {
    reach_error();
    abort();
  }
}

int main(void)
{
  for (int i = 0; i < 4; i++)
    a[i] = 2;
  for (int i = 0; i < 4; i++)
    narrower(a[i]);
  for (int i = 0; i < 4; i++)
    counts(a[i]);
  for (int i = 0; i < 4; i++)
    calls_unknown(a[i]);
  for (int i = 0; i < 4; i++)
    calls_pointer(a[i]);
  for (int i = 0; i < 4; i++)
    stops_first(a[i]);
  for (int i = 0; i < 4; i++)
    exits_first(a[i]);
  for (int i = 0; i < 4; i++)
    branches(a[i]);
  for (int i = 0; i < 4; i++)
    two(a[i], 0);
  for (int i = 0; i < 4; i++)
    no_body(a[i]);
  for (int i = 0; i < 4; i++)
    two_parameters(a[i]);
}

void two_parameters(cond, other) int cond, other;
{
  if (!cond)
  {
    reach_error();
    abort();
  }
}
