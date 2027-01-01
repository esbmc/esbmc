#include <unistd.h>

int main(void)
{
  // A null pointer when no user is logged in.
  return getlogin()[0];
}
