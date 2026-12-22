// Temporary manual verification harness for the C++ prompt template fallback.
// Usage: tpl_test <template_file> <mode: generic|gemma3|messages>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>

#include "nlohmann/json.hpp"
#include "runtime/components/prompt_template.h"

using json = nlohmann::ordered_json;

int main(int argc, char** argv) {
  if (argc < 3) return 2;
  std::ifstream in(argv[1], std::ios::binary);
  if (!in) { std::fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
  std::string tmpl((std::istreambuf_iterator<char>(in)),
                   std::istreambuf_iterator<char>());
  std::string mode = argv[2];
  litert::lm::PromptTemplate t(tmpl);
  litert::lm::PromptTemplateInput input;
  const json system_msg = {{"role", "system"}, {"content", "I am The System!"}};
  const json user1 = {{"role", "user"}, {"content", "I need help"}};
  const json assistant = {{"role", "assistant"}, {"content", "Hi, what can I do for you?"}};
  const json user2 = {{"role", "user"}, {"content", "Write a poem about a cat"}};
  input.messages = json::array({system_msg, user1, assistant, user2});
  // Also test content-as-list form (what conversation API produces).
  input.tools = json::array();
  input.add_generation_prompt = true;
  input.extra_context = json::object({{"enable_thinking", false}});
  if (mode == "generic") {
    const json s = {{"role", "system"}, {"content", {{{"type", "text"}, {"text", "I am The System!"}}}}};
    const json u1 = {{"role", "user"}, {"content", {{{"type", "text"}, {"text", "I need help"}}}}};
    const json a = {{"role", "assistant"}, {"content", {{{"type", "text"}, {"text", "Hi, what can I do for you?"}}}}};
    const json u2 = {{"role", "user"}, {"content", {{{"type", "text"}, {"text", "Write a poem about a cat"}}}}};
    input.messages = json::array({s, u1, a, u2});
    input.tools = json::array({{{"type", "function"}, {"function", {{"name", "GetWeather"}}}}});
    // Matches default generic_model template from model_type_utils.cc.
    std::string generic =
        "{%- for message in messages -%}"
        "{%- if message.role == 'user' %}U:{% elif message.role == 'assistant' %}A:{% elif message.role == 'system' %}S:{% endif -%}"
        "{%- for item in message.content %}"
        "{%- if item.type == 'text' %}{{ item.text }}"
        "{% elif item.type == 'image' -%}{{ '<start_of_image>' }}"
        "{%- elif item.type == 'audio' -%}{{ '<start_of_audio>' }}"
        "{%- endif -%}"
        "{%- endfor -%}"
        "{%- if message.role == 'user' %}|{% elif message.role == 'assistant' %}|{% elif message.role == 'system' %}|{% endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt %}A:{% endif -%}";
    litert::lm::PromptTemplate gt(generic);
    auto res = gt.Apply(input);
    if (!res.ok()) { std::printf("ERR: %s\n", res.status().ToString().c_str()); return 1; }
    std::printf("GENERIC=[%s]\n", res->c_str());
    return 0;
  }
  auto res = t.Apply(input);
  if (!res.ok()) { std::printf("ERR: %s\n", res.status().ToString().c_str()); return 1; }
  std::printf("%s", res->c_str());
  return 0;
}
