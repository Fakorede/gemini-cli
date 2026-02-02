/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { OpenRouter } from '@openrouter/sdk';
import type {
  ChatGenerationParams,
  ChatResponse,
  Message,
  ToolDefinitionJson,
} from '@openrouter/sdk/models';
import type { ChatStreamingResponseChunkData } from '@openrouter/sdk/models';
import {
  type Content,
  type Part,
  type Tool,
  type FunctionDeclaration,
  type GenerateContentParameters,
  type GenerateContentResponse,
  type CountTokensParameters,
  type CountTokensResponse,
  type EmbedContentParameters,
  type EmbedContentResponse,
  type Candidate,
  type GenerateContentResponseUsageMetadata,
  FinishReason,
} from '@google/genai';
import type { ContentGenerator } from './contentGenerator.js';

/**
 * Content generator that uses OpenRouter API instead of Google's Gemini API.
 * Translates between Gemini's format and OpenRouter's chat format.
 */
export class OpenRouterContentGenerator implements ContentGenerator {
  private readonly client: OpenRouter;
  private readonly defaultModel: string;

  constructor(apiKey: string, defaultModel: string = 'openai/gpt-4o') {
    this.client = new OpenRouter({
      apiKey,
    });
    this.defaultModel = defaultModel;
  }

  /**
   * Converts Gemini Content[] to OpenRouter Message[]
   */
  private contentsToMessages(
    contents: Content[],
    systemInstruction?: string,
  ): Message[] {
    const messages: Message[] = [];

    // Add system instruction as system message if provided
    if (systemInstruction) {
      messages.push({
        role: 'system',
        content: systemInstruction,
      });
    }

    for (const content of contents) {
      const role = content.role;
      const parts = content.parts || [];

      if (role === 'user') {
        // Check if this is a function response (tool result)
        const functionResponse = parts.find((p) => p.functionResponse);
        if (functionResponse?.functionResponse) {
          messages.push({
            role: 'tool',
            toolCallId: functionResponse.functionResponse.id || 'unknown',
            content: JSON.stringify(functionResponse.functionResponse.response),
          });
        } else {
          // Regular user message
          const textContent = this.partsToString(parts);
          if (textContent) {
            messages.push({
              role: 'user',
              content: textContent,
            });
          }
        }
      } else if (role === 'model') {
        // Check for function calls
        const functionCalls = parts.filter((p) => p.functionCall);
        const textParts = parts.filter(
          (p) => p.text && !p.thought && !p.functionCall,
        );
        const textContent = textParts.map((p) => p.text).join('');

        if (functionCalls.length > 0) {
          messages.push({
            role: 'assistant',
            content: textContent || null,
            toolCalls: functionCalls.map((p, index) => ({
              id: p.functionCall?.id || `call_${index}`,
              type: 'function' as const,
              function: {
                name: p.functionCall?.name || '',
                arguments: JSON.stringify(p.functionCall?.args || {}),
              },
            })),
          });
        } else if (textContent) {
          messages.push({
            role: 'assistant',
            content: textContent,
          });
        }
      }
    }

    return messages;
  }

  /**
   * Converts Gemini Parts to a single string
   */
  private partsToString(parts: Part[]): string {
    return parts
      .filter((p) => p.text && !p.thought)
      .map((p) => p.text)
      .join('');
  }

  /**
   * Converts Gemini Tools to OpenRouter tool definitions
   */
  private toolsToOpenRouter(tools?: Tool[]): ToolDefinitionJson[] | undefined {
    if (!tools || tools.length === 0) return undefined;

    const result: ToolDefinitionJson[] = [];

    for (const tool of tools) {
      if (tool.functionDeclarations) {
        for (const func of tool.functionDeclarations) {
          result.push(this.functionToOpenRouter(func));
        }
      }
    }

    return result.length > 0 ? result : undefined;
  }

  /**
   * Converts a single Gemini FunctionDeclaration to OpenRouter format
   */
  private functionToOpenRouter(func: FunctionDeclaration): ToolDefinitionJson {
    return {
      type: 'function',
      function: {
        name: func.name || '',
        description: func.description,
        parameters: func.parameters as Record<string, unknown> | undefined,
      },
    };
  }

  /**
   * Maps OpenRouter finish reason to Gemini FinishReason enum
   */
  private mapFinishReason(
    reason: string | null | undefined,
  ): FinishReason | undefined {
    if (!reason) return undefined;

    const reasonMap: Record<string, FinishReason> = {
      stop: FinishReason.STOP,
      length: FinishReason.MAX_TOKENS,
      tool_calls: FinishReason.STOP,
      content_filter: FinishReason.SAFETY,
      function_call: FinishReason.STOP,
    };

    return reasonMap[reason] || FinishReason.STOP;
  }

  /**
   * Helper to extract text from content items
   */
  private extractTextFromContentItems(contentItems: unknown[]): string {
    return contentItems
      .map((item) => {
        if (typeof item === 'object' && item !== null && 'text' in item) {
          return (item as { text?: string }).text || '';
        }
        return '';
      })
      .join('');
  }

  /**
   * Converts OpenRouter ChatResponse to Gemini GenerateContentResponse
   */
  private responseToGemini(
    response: ChatResponse,
    model: string,
  ): GenerateContentResponse {
    const candidates: Candidate[] = response.choices.map((choice) => {
      const parts: Part[] = [];

      // Add text content
      if (choice.message.content) {
        const content =
          typeof choice.message.content === 'string'
            ? choice.message.content
            : this.extractTextFromContentItems(choice.message.content);
        if (content) {
          parts.push({ text: content });
        }
      }

      // Add function calls
      if (choice.message.toolCalls) {
        for (const toolCall of choice.message.toolCalls) {
          parts.push({
            functionCall: {
              id: toolCall.id,
              name: toolCall.function.name,
              args: JSON.parse(toolCall.function.arguments || '{}'),
            },
          });
        }
      }

      return {
        content: {
          role: 'model' as const,
          parts,
        },
        finishReason: this.mapFinishReason(choice.finishReason),
        index: choice.index,
      } as Candidate;
    });

    const usageMetadata: GenerateContentResponseUsageMetadata | undefined =
      response.usage
        ? {
            promptTokenCount: response.usage.promptTokens,
            candidatesTokenCount: response.usage.completionTokens,
            totalTokenCount: response.usage.totalTokens,
          }
        : undefined;

    // Build the response with required helper methods
    const geminiResponse: GenerateContentResponse = {
      candidates,
      usageMetadata,
      modelVersion: response.model || model,
      responseId: response.id,
      // Helper getters - these are computed from candidates
      get text(): string | undefined {
        return candidates[0]?.content?.parts
          ?.filter((p) => p.text)
          .map((p) => p.text)
          .join('');
      },
      get functionCalls() {
        return candidates[0]?.content?.parts
          ?.filter((p) => p.functionCall)
          .map((p) => p.functionCall!);
      },
      get data(): string | undefined {
        return undefined;
      },
      get executableCode(): string | undefined {
        return undefined;
      },
      get codeExecutionResult(): string | undefined {
        return undefined;
      },
    };

    return geminiResponse;
  }

  /**
   * Converts OpenRouter streaming chunk to Gemini GenerateContentResponse
   */
  private streamChunkToGemini(
    chunk: ChatStreamingResponseChunkData,
    model: string,
  ): GenerateContentResponse {
    const candidates: Candidate[] = chunk.choices.map((choice) => {
      const parts: Part[] = [];

      // Add delta text content
      if (choice.delta?.content) {
        parts.push({ text: choice.delta.content });
      }

      // Add function calls from delta
      if (choice.delta?.toolCalls) {
        for (const toolCall of choice.delta.toolCalls) {
          if (toolCall.function) {
            parts.push({
              functionCall: {
                id: toolCall.id || '',
                name: toolCall.function.name || '',
                args: toolCall.function.arguments
                  ? JSON.parse(toolCall.function.arguments)
                  : {},
              },
            });
          }
        }
      }

      return {
        content: {
          role: 'model' as const,
          parts,
        },
        finishReason: choice.finishReason
          ? this.mapFinishReason(choice.finishReason)
          : undefined,
        index: choice.index,
      } as Candidate;
    });

    const usageMetadata: GenerateContentResponseUsageMetadata | undefined =
      chunk.usage
        ? {
            promptTokenCount: chunk.usage.promptTokens,
            candidatesTokenCount: chunk.usage.completionTokens,
            totalTokenCount: chunk.usage.totalTokens,
          }
        : undefined;

    // Build the response with required helper methods
    const geminiResponse: GenerateContentResponse = {
      candidates,
      usageMetadata,
      modelVersion: chunk.model || model,
      responseId: chunk.id,
      // Helper getters - these are computed from candidates
      get text(): string | undefined {
        return candidates[0]?.content?.parts
          ?.filter((p) => p.text)
          .map((p) => p.text)
          .join('');
      },
      get functionCalls() {
        return candidates[0]?.content?.parts
          ?.filter((p) => p.functionCall)
          .map((p) => p.functionCall!);
      },
      get data(): string | undefined {
        return undefined;
      },
      get executableCode(): string | undefined {
        return undefined;
      },
      get codeExecutionResult(): string | undefined {
        return undefined;
      },
    };

    return geminiResponse;
  }

  /**
   * Extracts Tool[] from tools config
   */
  private extractTools(tools: unknown): Tool[] | undefined {
    if (!tools) return undefined;
    if (!Array.isArray(tools)) return undefined;

    // Filter to only include Tool objects (those with functionDeclarations)
    return tools.filter(
      (t): t is Tool =>
        typeof t === 'object' &&
        t !== null &&
        'functionDeclarations' in t &&
        Array.isArray((t as Tool).functionDeclarations),
    );
  }

  /**
   * Builds OpenRouter request from Gemini parameters
   */
  private buildRequest(
    req: GenerateContentParameters,
  ): ChatGenerationParams & { stream?: boolean } {
    const contents = Array.isArray(req.contents)
      ? req.contents
      : [req.contents];
    const systemInstruction =
      typeof req.config?.systemInstruction === 'string'
        ? req.config.systemInstruction
        : undefined;

    const messages = this.contentsToMessages(
      contents as Content[],
      systemInstruction,
    );
    const extractedTools = this.extractTools(req.config?.tools);
    const openRouterTools = this.toolsToOpenRouter(extractedTools);

    // Always use the OpenRouter model (from OPENROUTER_MODEL env var or default)
    // since Gemini model names in req.model are not valid for OpenRouter
    const request: ChatGenerationParams & { stream?: boolean } = {
      model: this.defaultModel,
      messages,
      stream: false,
    };

    if (openRouterTools) {
      request.tools = openRouterTools;
    }

    // Map generation config
    if (req.config?.temperature !== undefined) {
      request.temperature = req.config.temperature;
    }
    if (req.config?.maxOutputTokens !== undefined) {
      request.maxTokens = req.config.maxOutputTokens;
    }
    if (req.config?.topP !== undefined) {
      request.topP = req.config.topP;
    }
    if (req.config?.stopSequences !== undefined) {
      request.stop = req.config.stopSequences;
    }

    return request;
  }

  async generateContent(
    req: GenerateContentParameters,
    _userPromptId: string,
  ): Promise<GenerateContentResponse> {
    const request = this.buildRequest(req);
    request.stream = false;

    const response = (await this.client.chat.send(request)) as ChatResponse;
    return this.responseToGemini(response, this.defaultModel);
  }

  async generateContentStream(
    req: GenerateContentParameters,
    _userPromptId: string,
  ): Promise<AsyncGenerator<GenerateContentResponse>> {
    const request = this.buildRequest(req);
    request.stream = true;

    const stream = await this.client.chat.send(
      request as ChatGenerationParams & { stream: true },
    );

    const model = this.defaultModel;

    const streamGenerator = async function* (
      context: OpenRouterContentGenerator,
    ): AsyncGenerator<GenerateContentResponse> {
      for await (const chunk of stream) {
        yield context.streamChunkToGemini(chunk, model);
      }
    };

    return streamGenerator(this);
  }

  async countTokens(_req: CountTokensParameters): Promise<CountTokensResponse> {
    // OpenRouter doesn't have a native token counting endpoint
    // Return an estimate based on character count (rough approximation)
    const contents = Array.isArray(_req.contents)
      ? _req.contents
      : [_req.contents];
    const text = contents
      .map((c) => {
        const content = c as Content;
        return content.parts?.map((p) => p.text || '').join('') || '';
      })
      .join('');

    // Rough estimate: ~4 characters per token
    const estimatedTokens = Math.ceil(text.length / 4);

    return {
      totalTokens: estimatedTokens,
    };
  }

  async embedContent(
    _req: EmbedContentParameters,
  ): Promise<EmbedContentResponse> {
    // OpenRouter supports embeddings through specific models
    // For now, throw an error indicating this needs to be configured
    throw new Error(
      'Embedding is not yet supported with OpenRouter. Use an embedding-specific model.',
    );
  }
}
