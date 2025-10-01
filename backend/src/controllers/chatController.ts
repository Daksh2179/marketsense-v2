import { Request, Response } from 'express';
import huggingfaceService from '../services/huggingfaceService';
import logger from '../utils/logger';

interface ChatRequest {
  message: string;
  conversationId?: string;
  context?: {
    ticker?: string;
    portfolioData?: any;
    marketData?: any;
  };
}

interface ChatResponse {
  message: string;
  conversationId: string;
  timestamp: string;
  context?: any;
}

export const sendChatMessage = async (req: Request, res: Response): Promise<void> => {
  try {
    const { message, conversationId = 'default', context }: ChatRequest = req.body;

    if (!message || message.trim().length === 0) {
      res.status(400).json({
        error: 'Message is required',
        details: 'Please provide a valid message'
      });
      return;
    }

    logger.info(`Processing chat message for conversation ${conversationId}`);

    // Generate response using Hugging Face
    const response = await huggingfaceService.generateChatResponse(
      message.trim(),
      conversationId,
      context
    );

    const chatResponse: ChatResponse = {
      message: response,
      conversationId,
      timestamp: new Date().toISOString(),
      context: context || null
    };

    res.status(200).json(chatResponse);

  } catch (error) {
    logger.error('Error in chat controller:', error);
    
    res.status(500).json({
      error: 'Failed to process chat message',
      details: 'An error occurred while generating the response. Please try again.',
      message: 'I apologize, but I encountered an issue processing your request. Please try again or rephrase your question.'
    });
  }
};

export const getMarketInsights = async (req: Request, res: Response): Promise<void> => {
  try {
    const { ticker, includeNews = true, includeTechnical = true } = req.query;

    if (!ticker) {
      res.status(400).json({
        error: 'Ticker is required',
        details: 'Please provide a stock ticker symbol'
      });
      return;
    }

    logger.info(`Generating market insights for ${ticker}`);

    // Mock data - in production, fetch from your data services
    const priceData = {
      currentPrice: 150.25,
      change: 2.5,
      changePercent: 1.69,
      volume: 1234567
    };

    const newsData = [
      `${ticker} reports strong quarterly earnings`,
      `${ticker} announces new product launch`,
      `Industry outlook remains positive for ${ticker} sector`
    ];

    const technicalIndicators = {
      rsi: 62.5,
      macd: 0.25,
      movingAverage20: 148.50,
      movingAverage50: 145.20
    };

    // Generate insights using Hugging Face
    const insights = await huggingfaceService.generateStockInsights(
      ticker as string,
      priceData,
      newsData,
      technicalIndicators
    );

    res.status(200).json({
      ticker,
      insights,
      priceData,
      technicalIndicators: includeTechnical ? technicalIndicators : undefined,
      newsData: includeNews ? newsData : undefined,
      timestamp: new Date().toISOString()
    });

  } catch (error) {
    logger.error('Error generating market insights:', error);
    
    res.status(500).json({
      error: 'Failed to generate market insights',
      details: 'An error occurred while analyzing market data'
    });
  }
};

export const analyzePortfolio = async (req: Request, res: Response): Promise<void> => {
  try {
    const { positions, totalValue, riskTolerance } = req.body;

    if (!positions || !Array.isArray(positions)) {
      res.status(400).json({
        error: 'Portfolio positions are required',
        details: 'Please provide an array of portfolio positions'
      });
      return;
    }

    logger.info('Analyzing portfolio performance');

    const portfolioData = {
      positions,
      totalValue: totalValue || positions.reduce((sum: number, pos: any) => sum + (pos.value || 0), 0),
      riskTolerance: riskTolerance || 'medium',
      timestamp: new Date().toISOString()
    };

    // Analyze portfolio using Hugging Face
    const analysis = await huggingfaceService.analyzePortfolio(portfolioData);

    res.status(200).json({
      analysis,
      portfolioData: {
        totalPositions: positions.length,
        totalValue: portfolioData.totalValue,
        riskTolerance: portfolioData.riskTolerance
      },
      timestamp: new Date().toISOString()
    });

  } catch (error) {
    logger.error('Error analyzing portfolio:', error);
    
    res.status(500).json({
      error: 'Failed to analyze portfolio',
      details: 'An error occurred while analyzing your portfolio'
    });
  }
};

export const clearConversation = async (req: Request, res: Response): Promise<void> => {
  try {
    const { conversationId = 'default' } = req.params;

    huggingfaceService.clearConversation(conversationId);
    
    logger.info(`Cleared conversation ${conversationId}`);

    res.status(200).json({
      message: 'Conversation cleared successfully',
      conversationId
    });

  } catch (error) {
    logger.error('Error clearing conversation:', error);
    
    res.status(500).json({
      error: 'Failed to clear conversation',
      details: 'An error occurred while clearing the conversation'
    });
  }
};

export const getSentimentAnalysis = async (req: Request, res: Response): Promise<void> => {
  try {
    const { headlines } = req.body;

    if (!headlines || !Array.isArray(headlines)) {
      res.status(400).json({
        error: 'Headlines are required',
        details: 'Please provide an array of news headlines'
      });
      return;
    }

    logger.info(`Analyzing sentiment for ${headlines.length} headlines`);

    // Analyze market sentiment using Hugging Face
    const analysis = await huggingfaceService.analyzeMarketSentiment(headlines);

    res.status(200).json({
      analysis,
      inputCount: headlines.length,
      timestamp: new Date().toISOString()
    });

  } catch (error) {
    logger.error('Error analyzing sentiment:', error);
    
    res.status(500).json({
      error: 'Failed to analyze sentiment',
      details: 'An error occurred while analyzing news sentiment'
    });
  }
};

export const getAvailableModels = async (req: Request, res: Response): Promise<void> => {
  try {
    const models = await huggingfaceService.getAvailableModels();
    
    res.status(200).json({
      models,
      count: models.length,
      provider: 'Hugging Face'
    });

  } catch (error) {
    logger.error('Error fetching available models:', error);
    
    res.status(500).json({
      error: 'Failed to fetch available models',
      details: 'An error occurred while fetching model information'
    });
  }
};