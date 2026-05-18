/**
 * LLM Client — OpenAI-compatible API abstraction.
 * Supports OpenAI, DeepSeek, and any OpenAI-compatible endpoint.
 *
 * OpenAI:   baseURL = 'https://api.openai.com/v1', model = 'gpt-4o-mini'
 * DeepSeek: baseURL = 'https://api.deepseek.com', model = 'deepseek-v4-flash'
 */

import OpenAI from 'openai';

export interface LLMConfig {
  apiKey: string;
  baseURL?: string;
  model?: string;
}

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface ChatResult {
  content: string;
  model: string;
  usage?: { promptTokens: number; completionTokens: number };
}

export class LLMClient {
  readonly client: OpenAI;
  readonly model: string;

  constructor(config: LLMConfig) {
    this.client = new OpenAI({
      apiKey: config.apiKey,
      baseURL: config.baseURL || 'https://api.openai.com/v1',
    });
    this.model = config.model || 'gpt-4o-mini';
  }

  async chat(
    messages: ChatMessage[],
    opts?: { temperature?: number; maxTokens?: number },
  ): Promise<ChatResult> {
    const response = await this.client.chat.completions.create({
      model: this.model,
      temperature: opts?.temperature ?? 0,
      max_tokens: opts?.maxTokens ?? 512,
      messages,
    });

    return {
      content: response.choices[0].message.content || '',
      model: response.model,
      usage: response.usage
        ? {
            promptTokens: response.usage.prompt_tokens,
            completionTokens: response.usage.completion_tokens,
          }
        : undefined,
    };
  }
}
