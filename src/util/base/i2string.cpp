#include <cstdio>
#include <cstring>
#include <util/base/i2string.h>

std::string i2string(int i)
{
  char buffer[100];
  snprintf(buffer, sizeof(buffer), "%d", i);
  return buffer;
}

std::string i2string(signed long int i)
{
  char buffer[100];
  snprintf(buffer, sizeof(buffer), "%ld", i);
  return buffer;
}

std::string i2string(unsigned i)
{
  char buffer[100];
  snprintf(buffer, sizeof(buffer), "%u", i);
  return buffer;
}

std::string i2string(unsigned long int i)
{
  char buffer[100];
  snprintf(buffer, sizeof(buffer), "%lu", i);
  return buffer;
}
